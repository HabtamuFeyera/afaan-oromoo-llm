# Contamination audit of African news benchmarks (paper 2)

*Already Seen: Most of an African News Benchmark Is in Common Pretraining Corpora, and Larger Models
Remember It.* Preprint: [doi:10.5281/zenodo.24305615](https://doi.org/10.5281/zenodo.24305615)
([`paper/main.pdf`](paper/main.pdf)). The preprint covers MasakhaNEWS and three models; the code and
results here also cover XL-Sum, seven AfriqueLLM models in four families and a task-score test.

## Findings

- **77% of MasakhaNEWS test articles** (3,752 of 4,872, 14 African languages) are in the training split
  of at least one of AfriBERTa, WURA and FineWeb-2: their headline as a phrase, half of their 13-grams,
  or the same page URL. WURA alone contains 81% of the articles it covers (91-93% for seven languages).
- **13-gram checks miss short text**: 61% of the test headlines found in AfriBERTa sit inside flattened
  web pages (menus, "related stories" lists) with little article text around them.
- **Little clean data remains**: 1,120 test articles (23%); 15-37 for nine languages.
- **XL-Sum is contaminated even more**: 6,726 of 7,875 test articles (85%) in its 10 African languages,
  and 79% of the reference summaries that XL-Sum models are scored against.
- **Memorization in every recent model family, growing with size**: using WURA's random train/eval split as
  a natural experiment (1,436 seen vs 265 held-out articles), AfriTeVa V2 shows none (AUC 0.50). AfriqueLLM
  models do: Qwen3.5 0.53 / 0.64 / 0.68 at 0.8B / 4B / 9B, Qwen3 0.58 / 0.60 at 4B / 8B (calibrated by the
  base model), Gemma 3 4B 0.61 and Llama 3.1 8B 0.67 (uncalibrated: their base models are gated); all
  p = 0.0001. It is weakest for Amharic and Swahili, the languages with the most WURA data. The base models,
  which never saw WURA, show none (AUC 0.49-0.52).
- **No task-score inflation found**: on headline generation, AfriqueQwen3.5 4B scores seen and held-out
  articles alike (chrF +0.4 points, p = 0.36); an inflation above about 2.5 chrF points is ruled out.

## Release

- [`release/contamination_<lang>_<split>.tsv`](release): for every MasakhaNEWS dev/test article (row index
  in the official TSV), whether it is in AfriBERTa, WURA or FineWeb-2 training data, and whether it is clean.
- [`release/clean_counts.json`](release/clean_counts.json): clean / total per language and split.
- `results/`: per-article flags and scores (indices, URLs and numbers only; no benchmark or corpus text).
  `flags_<corpus>_*` are for MasakhaNEWS, `flags_xlsum-<corpus>_*` for XL-Sum titles and articles,
  `flags_xlsum_summary-<corpus>_*` for XL-Sum reference summaries. The generated headlines of the task test
  are kept out (they can repeat benchmark headlines); `task_<model>.jsonl` holds their scores.

## Reproduce

```bash
python audit/scripts/01_download.py                 # MasakhaNEWS + AfriBERTa corpus
python audit/scripts/01_download.py --wura          # ~10 GB
python audit/scripts/01_download.py --fineweb2      # ~5 GB
python audit/scripts/01_download.py --xlsum         # XL-Sum, 10 African languages
for b in masakhanews xlsum xlsum_summary; do
  python audit/scripts/02_overlap.py --corpus afriberta --benchmark $b
  python audit/scripts/02_overlap.py --corpus wura --jobs 6 --benchmark $b
  python audit/scripts/02_overlap.py --corpus fineweb2 --jobs 7 --benchmark $b
done
python audit/scripts/03_summary.py                  # also --split dev, --benchmark xlsum|xlsum_summary
python audit/scripts/04_groups.py
for m in afriteva-base afriteva-large afrique qwen-base afrique-4b qwen-4b-base afrique-9b qwen-9b-base \
         afriqueqwen3-4b qwen3-4b-base afriqueqwen3-8b qwen3-8b-base afriquegemma-4b afriquellama-8b; do
  python audit/scripts/05_memorization.py --model $m
done
python audit/scripts/06_effect.py
python audit/scripts/07_release.py
python audit/scripts/08_mechanism.py
for m in afrique qwen-base afrique-4b qwen-4b-base; do
  python audit/scripts/10_task.py --model $m        # headline generation
done
python audit/scripts/10_task.py --analyse
python audit/scripts/09_figures.py --all            # figures for all model families (audit/figures)
sh audit/paper/build.sh                             # preprint figures (09) + PDF; needs Tectonic
```

Data goes to the git-ignored `audit/data/`. Everything runs on one laptop (Apple M1 Max, 64 GB): each
overlap audit takes under 30 minutes, each model 4-45 minutes (8B and larger in bfloat16), each headline
run up to about 95 minutes.

Note for anyone reusing AfriTeVa V2: its sentinel tokens are the last SentencePiece ids (149999, 149998,
...), not the 100 extra ids the Hugging Face T5 tokenizer appends.
