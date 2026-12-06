# Incident packs - sources

The two client packs are the same real public packs as Project 1
(Agent Deployment Factory). See data/bluebird-travel/SOURCES.md and
data/harbour-library/SOURCES.md for the doc and table URLs.

The 8 incidents in this folder are deliberately built cases, not real
production logs. Each one has a known expected root cause, written in
the incident file. The diagnoser never reads that field - it works
only from the question, the bad answer, the retrieved docs and the
tool result. The expected cause is used afterwards, in the report,
to say whether the diagnosis matched.

Fix docs in data/fix_docs/ are real public sources, added only in the
sandbox fix run, never to the original pack:
- 05-pet-travel-abroad.md - https://www.gov.uk/taking-your-pet-abroad
- 05-ebooks.md - https://en.wikipedia.org/wiki/Ebook
