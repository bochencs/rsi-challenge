# Author/verifier-only data
final.jsonl contains the first 128 SHA256(question.strip())-sorted rows of
the official GSM8K test split at the revision recorded in the manifest.
Questions and complete original labels are preserved. Do not copy this
directory into the agent image or pass its labels to curriculum training.
Original upstream MIT license bytes are retained as LICENSE.gsm8k.
This directory is not a final evaluator; the verifier is separately owned.
