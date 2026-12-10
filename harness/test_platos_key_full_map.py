"""Compare the published thin map with our truncation and test new fit subjects."""

from pathlib import Path
from unicodedata import normalize

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from compare_capital_residual import checkpoint_for
from diagnose_platos_key_rank import DONOR_BLOCK, RECIPIENT_BLOCK, scan, scan_fit_contexts
from test_platos_key_donor import fit_map, load_cases, prompt_inputs, run_answer, transfer_pairs, translate


# 1. New fit subjects only. The benchmark subjects and wording come from the existing run.
REGIONAL_FACTS = (
    ("Australian state of New South Wales", "Sydney"),
    ("Australian state of Victoria", "Melbourne"),
    ("Australian state of Queensland", "Brisbane"),
    ("Australian state of Western Australia", "Perth"),
    ("Australian state of South Australia", "Adelaide"),
    ("Australian state of Tasmania", "Hobart"),
    ("Australian Capital Territory", "Canberra"),
    ("Northern Territory of Australia", "Darwin"),
    ("German state of Baden-Württemberg", "Stuttgart"),
    ("German state of Bavaria", "Munich|München"),
    ("German state of Brandenburg", "Potsdam"),
    ("German state of Hesse", "Wiesbaden"),
    ("German state of Lower Saxony", "Hanover|Hannover"),
    ("German state of Mecklenburg-Western Pomerania", "Schwerin"),
    ("German state of North Rhine-Westphalia", "Düsseldorf|Duesseldorf"),
    ("German state of Rhineland-Palatinate", "Mainz"),
    ("German state of Saarland", "Saarbrücken|Saarbruecken"),
    ("German state of Saxony", "Dresden"),
    ("German state of Saxony-Anhalt", "Magdeburg"),
    ("German state of Schleswig-Holstein", "Kiel"),
    ("German state of Thuringia", "Erfurt"),
    ("Brazilian state of Acre", "Rio Branco"),
    ("Brazilian state of Alagoas", "Maceió"),
    ("Brazilian state of Amapá", "Macapá"),
    ("Brazilian state of Amazonas", "Manaus"),
    ("Brazilian state of Bahia", "Salvador"),
    ("Brazilian state of Ceará", "Fortaleza"),
    ("Brazilian state of Espírito Santo", "Vitória"),
    ("Brazilian state of Goiás", "Goiânia"),
    ("Brazilian state of Maranhão", "São Luís"),
    ("Brazilian state of Mato Grosso", "Cuiabá"),
    ("Brazilian state of Mato Grosso do Sul", "Campo Grande"),
    ("Brazilian state of Minas Gerais", "Belo Horizonte"),
    ("Brazilian state of Pará", "Belém"),
    ("Brazilian state of Paraíba", "João Pessoa"),
    ("Brazilian state of Paraná", "Curitiba"),
    ("Brazilian state of Pernambuco", "Recife"),
    ("Brazilian state of Piauí", "Teresina"),
    ("Brazilian state of Rio Grande do Norte", "Natal"),
    ("Brazilian state of Rio Grande do Sul", "Porto Alegre"),
    ("Brazilian state of Rondônia", "Porto Velho"),
    ("Brazilian state of Roraima", "Boa Vista"),
    ("Brazilian state of Santa Catarina", "Florianópolis"),
    ("Brazilian state of Sergipe", "Aracaju"),
    ("Brazilian state of Tocantins", "Palmas"),
)


def regional_cases():
    cases = []
    for place, labels in REGIONAL_FACTS:
        subject = "the " + place
        aliases = set(labels.casefold().split("|"))
        aliases.update(normalize("NFKD", value).encode("ascii", "ignore").decode()
                       for value in tuple(aliases))
        cases.append((subject.casefold(), subject, frozenset(aliases), "capital"))
    return cases


# 2. Implement the formula as written. Here activation vectors are rows.
def fit_thin(source, target, shuffle=False):
    source, target = source.float(), target.float()
    donor_mean, recipient_mean = source.mean(0), target.mean(0)
    x, y = source - donor_mean, target - recipient_mean
    cross = x.T @ (y.roll(1, dims=0) if shuffle else y)
    u, _, vh = torch.linalg.svd(cross, full_matrices=False)
    rotation = u @ vh
    return donor_mean, recipient_mean, rotation, y.norm() / x.norm()


def apply_thin(vectors, fit):
    donor_mean, recipient_mean, rotation, scale = fit
    return recipient_mean + scale * ((vectors.float() - donor_mean) @ rotation)


def fit_rows(original, donor, recipient, extra_donor, extra_recipient):
    matched = sorted(extra_donor.keys() & extra_recipient.keys())
    source = [donor[case[0]][2] for case in original] + [extra_donor[key] for key in matched]
    target = [recipient[case[0]][2] for case in original] + [extra_recipient[key] for key in matched]
    return torch.stack(source), torch.stack(target), len(matched)


@torch.inference_mode()
def main():
    specs, (initial, validation, benchmark) = load_cases(Path(__file__).parent)
    regional = regional_cases()
    cases = initial + regional + validation + benchmark
    if len({case[0] for case in cases}) != len(cases):
        raise RuntimeError("Expected distinct subjects across fit, validation, and benchmark")
    device = torch.device("cuda:0")

    records, contexts = {}, {}
    for size, block in (("large", DONOR_BLOCK), ("small", RECIPIENT_BLOCK)):
        print(f"Scanning {size}: {len(cases)} original-wording prompts plus fit contexts", flush=True)
        checkpoint = checkpoint_for(specs[size])
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
        ).to(device).eval()
        records[size] = scan(model, tokenizer, cases, block, device)
        contexts[size] = scan_fit_contexts(model, tokenizer, initial, block, device)
        if size == "large":
            del model
            torch.cuda.empty_cache()

    donor, recipient = records["large"], records["small"]

    def jointly_recalled(group):
        return [case for case in group if donor[case[0]][0] and recipient[case[0]][0]]

    original = jointly_recalled(initial)
    new = jointly_recalled(regional)
    x, y, contexts_count = fit_rows(original, donor, recipient, contexts["large"], contexts["small"])
    print(f"Coverage original_subjects={len(original)} extra_contexts={contexts_count} "
          f"new_regional_joint={len(new)}/{len(regional)} donor_block={DONOR_BLOCK} "
          f"recipient_block={RECIPIENT_BLOCK}", flush=True)
    if (len(original), contexts_count) != (34, 73):
        print("Summary unevaluable: original 107 fitting rows did not reproduce", flush=True)
        return

    # 3. Hold data fixed for the implementation comparison and grow data for the next arm.
    eval_cases = validation + benchmark
    eval_sources = torch.stack([donor[case[0]][2] for case in eval_cases])
    restricted = fit_map(x, y)
    restricted_regional = None
    translated = {"truncated": translate(eval_sources, restricted)}
    original_map = fit_thin(x, y)
    translated["paper"] = apply_thin(eval_sources, original_map)
    print(f"Fit truncated_rank={restricted[2].shape[1]} paper_matrix={tuple(original_map[2].shape)}",
          flush=True)
    del original_map
    translated["paper_shuffle"] = apply_thin(eval_sources, fit_thin(x, y, shuffle=True))
    if new:
        expanded_x = torch.cat((x, torch.stack([donor[case[0]][2] for case in new]).float()))
        expanded_y = torch.cat((y, torch.stack([recipient[case[0]][2] for case in new]).float()))
        restricted_regional = fit_map(expanded_x, expanded_y)
        translated["truncated_regional"] = translate(eval_sources, restricted_regional)
        translated["paper_regional"] = apply_thin(eval_sources, fit_thin(expanded_x, expanded_y))
        translated["regional_shuffle"] = apply_thin(eval_sources, fit_thin(expanded_x, expanded_y, shuffle=True))
        print(f"Fit regional_rows={len(expanded_x)} regional_learned_rank={restricted_regional[2].shape[1]}",
              flush=True)

    vectors = {label: dict(zip((case[0] for case in eval_cases), rows.to(device=device, dtype=torch.bfloat16)))
               for label, rows in translated.items()}

    def score(case, expected, vector):
        ids, pos = prompt_inputs(tokenizer, case[1], device, case[3])
        correct, text, _ = run_answer(model, tokenizer, ids, pos, expected, patch=(RECIPIENT_BLOCK, vector))
        return correct, text

    def projected(native, fit):
        target_mean, axes = fit[1], fit[3]
        delta = native.float() - target_mean
        return target_mean + (delta @ axes) @ axes.T

    def summarize(label, totals, count):
        print(f"Summary {label} " + " ".join(f"{key}={value}/{count}" for key, value in totals.items()),
              flush=True)

    # 4. Measure distinct-subject swaps, same-fact recall, and losses on clean answers.
    for label, cases in (("validation", validation), ("interchange", benchmark)):
        swaps = transfer_pairs(jointly_recalled(cases))
        totals = dict.fromkeys((*vectors, "native_full", "native_projected"), 0)
        if restricted_regional is not None:
            totals["native_projected_regional"] = 0
        for giver, receiver in swaps:
            native = recipient[giver[0]][2]
            replacements = {name: rows[giver[0]] for name, rows in vectors.items()}
            replacements.update(native_full=native, native_projected=projected(native, restricted))
            if restricted_regional is not None:
                replacements["native_projected_regional"] = projected(native, restricted_regional)
            for name, vector in replacements.items():
                totals[name] += score(receiver, giver[2], vector)[0]
        summarize(label, totals, len(swaps))

    misses, guards = [], []
    for case in benchmark:
        key, subject, answers, relation = case
        if recipient[key][0]:
            if len(guards) < 12:
                guards.append(case)
        elif donor[key][0]:
            reworded, pos = prompt_inputs(tokenizer, subject, device, relation, rewrite=True)
            if run_answer(model, tokenizer, reworded, pos, answers)[0]:
                misses.append(case)

    for label, group in (("recall", misses), ("guard", guards)):
        totals = dict.fromkeys(vectors, 0)
        for case in group:
            for name, rows in vectors.items():
                correct, text = score(case, case[2], rows[case[0]])
                totals[name] += correct
                if label == "recall" and correct:
                    print(f"Rescue {case[1]!r} {name} completion={text!r}", flush=True)
        summarize(label, totals, len(group))


if __name__ == "__main__":
    main()
