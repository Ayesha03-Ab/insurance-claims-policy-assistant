# Evaluation results

- LLM: `none (template answers)` | embeddings: `hash:384` | reranker: `lexical`
- Questions: **88**
- Routing accuracy: **100%**
- Answer content correct: **100%**
- Retrieval hit (right policy section found, 22 questions): **100%**
- Overall pass rate: **100%** (88/88)

## By category

| category        |   questions |   passed |   route_acc |   pass_rate |
|:----------------|------------:|---------:|------------:|------------:|
| claim_amount    |           4 |        4 |           1 |           1 |
| claim_analysis  |           5 |        5 |           1 |           1 |
| claim_documents |           7 |        7 |           1 |           1 |
| claim_status    |          14 |       14 |           1 |           1 |
| customer_lookup |           2 |        2 |           1 |           1 |
| guardrail       |           4 |        4 |           1 |           1 |
| hallucination   |           2 |        2 |           1 |           1 |
| hospital        |           4 |        4 |           1 |           1 |
| no_guarantee    |           1 |        1 |           1 |           1 |
| not_found       |           3 |        3 |           1 |           1 |
| out_of_scope    |           2 |        2 |           1 |           1 |
| paraphrase      |           9 |        9 |           1 |           1 |
| policy_coverage |           1 |        1 |           1 |           1 |
| policy_lookup   |           2 |        2 |           1 |           1 |
| policy_rag      |          21 |       21 |           1 |           1 |
| stats           |           7 |        7 |           1 |           1 |
