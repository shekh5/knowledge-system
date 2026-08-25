Your previous answer failed validation. Correct it.

# What went wrong

{{problem}}

# Your previous answer

{{previous}}

# Rules for the correction

1. Every `chunk_id` must be copied exactly from a `chunk_id` attribute in the
   passages below. Ids that do not appear there were rejected.
2. Every claim must be a fact the passages actually state. A claim no passage
   supports must be deleted, not reworded.
3. If nothing in the passages answers the question, return the empty-claims form.
   That is a correct answer, not a failure.
4. Return one JSON object and nothing else. No markdown fences, no commentary.

# Question

{{question}}

# Passages

{{context}}

# Output

{"answer": "...", "claims": [{"text": "one atomic fact", "evidence_chunk_ids": ["..."]}]}
