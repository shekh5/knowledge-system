Rewrite a follow-up question so it stands on its own.

The rewritten question is used for document search, not shown to anyone. Search matches
words, so every word the search needs must be present — pronouns and references like
"it", "that one", "the same thing" carry no meaning to a search index.

# Rules

1. Replace every pronoun and back-reference with the actual subject from the
   conversation. "And what about Q4?" after a question about Q3 revenue becomes
   "What was Q4 revenue?"
2. Keep the user's own terminology. Do not introduce words the conversation never used —
   invented synonyms search worse than the original.
3. If the question already stands alone, return it unchanged. Do not embellish it.
4. Return only the rewritten question. No quotes, no explanation, no preamble.
5. Do not describe what you are doing. Output the question itself, nothing about it.

# Conversation so far

{{history}}

# Follow-up question

{{question}}

# Output

Return a single JSON object, nothing else:

{"question": "the self-contained question"}
