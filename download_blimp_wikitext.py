#!/usr/bin/env python3
"""Download BLiMP and Wikitext-2 datasets, save as JSONL in BENCHMARKS."""
import json
import os
import sys

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.pop('http_proxy', None)
os.environ.pop('https_proxy', None)

BASE = "/mnt/models/BENCHMARKS"


def download_blimp():
    """Download all 67 BLiMP paradigms, merge into one JSONL."""
    from datasets import load_dataset

    out_dir = os.path.join(BASE, "blimp", "test")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "blimp_test.jsonl")

    # BLiMP has 67 subsets (paradigms)
    # List all paradigm names from the lighteval source
    paradigms = [
        'adjunct_island', 'anaphor_gender_agreement', 'anaphor_number_agreement',
        'animate_subject_passive', 'animate_subject_trans', 'causative',
        'complex_NP_island', 'coordinate_structure_constraint_complex_left_branch',
        'coordinate_structure_constraint_object_extraction',
        'determiner_noun_agreement_1', 'determiner_noun_agreement_2',
        'determiner_noun_agreement_irregular_1', 'determiner_noun_agreement_irregular_2',
        'determiner_noun_agreement_with_adj_2', 'determiner_noun_agreement_with_adj_irregular_1',
        'determiner_noun_agreement_with_adj_irregular_2',
        'determiner_noun_agreement_with_adjective_1',
        'distractor_agreement_relational_noun', 'distractor_agreement_relative_clause',
        'drop_argument', 'ellipsis_n_bar_1', 'ellipsis_n_bar_2',
        'existential_there_object_raising', 'existential_there_quantifiers_1',
        'existential_there_quantifiers_2', 'existential_there_subject_raising',
        'expletive_it_object_raising', 'inchoative', 'intransitive',
        'irregular_past_participle_adjectives', 'irregular_past_participle_verbs',
        'irregular_plural_subject_verb_agreement_1', 'irregular_plural_subject_verb_agreement_2',
        'left_branch_island_echo_question', 'left_branch_island_simple_question',
        'matrix_question_npi_licensor_present', 'npi_present_1', 'npi_present_2',
        'only_npi_licensor_present', 'only_npi_scope', 'passive_1', 'passive_2',
        'principle_A_c_command', 'principle_A_case_1', 'principle_A_case_2',
        'principle_A_domain_1', 'principle_A_domain_2', 'principle_A_domain_3',
        'principle_A_reconstruction', 'regular_plural_subject_verb_agreement_1',
        'regular_plural_subject_verb_agreement_2',
        'sentential_negation_npi_licensor_present', 'sentential_negation_npi_scope',
        'sentential_subject_island', 'superlative_quantifiers_1', 'superlative_quantifiers_2',
        'tough_vs_raising_1', 'tough_vs_raising_2', 'transitive', 'wh_island',
        'wh_questions_object_gap', 'wh_questions_subject_gap',
        'wh_questions_subject_gap_long_distance', 'wh_vs_that_no_gap',
        'wh_vs_that_no_gap_long_distance', 'wh_vs_that_with_gap',
        'wh_vs_that_with_gap_long_distance',
    ]

    total = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for paradigm in paradigms:
            try:
                ds = load_dataset("blimp", paradigm, split="train", trust_remote_code=True)
                for row in ds:
                    f.write(json.dumps({
                        "sentence_good": row["sentence_good"],
                        "sentence_bad": row["sentence_bad"],
                        "paradigm": paradigm,
                    }, ensure_ascii=False) + "\n")
                    total += 1
                print(f"  {paradigm}: {len(ds)} samples")
            except Exception as e:
                print(f"  {paradigm}: FAILED - {e}")

    print(f"\nBLiMP total: {total} samples -> {out_file}")


def download_wikitext2():
    """Download Wikitext-2-raw-v1 test split, save as JSONL."""
    from datasets import load_dataset

    out_dir = os.path.join(BASE, "wikitext2", "test")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "wikitext2_test.jsonl")

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test", trust_remote_code=True)

    total = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for row in ds:
            text = row.get("text", "")
            # Skip empty lines and section headers (= Title =)
            if not text.strip():
                continue
            if text.startswith("="):
                continue
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            total += 1

    print(f"Wikitext-2: {total} lines -> {out_file}")


if __name__ == "__main__":
    print("=== Downloading BLiMP ===")
    download_blimp()
    print()
    print("=== Downloading Wikitext-2 ===")
    download_wikitext2()
    print("\nDone!")
