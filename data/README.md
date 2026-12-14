# Corpus Data

This directory contains the source manifest and the factual summaries used by the assistant.

## How the corpus was made
The corpus consists of short factual summaries of three MIT Registrar pages, snapshotted on 2026-12-13. 
- [Registration Information](https://registrar.mit.edu/registration-academics/registration-information)
- [Academic Calendar](https://registrar.mit.edu/calendar)
- [Key Dates](https://registrar.mit.edu/calendar/current-key-dates)

These summaries were created to provide a focused set of facts for testing RAG systems. The dates and details are specific to the 2026-2027 academic year as listed on those pages on the access date.

## How to recreate it
To recreate this corpus, visit the URLs listed above and summarize the key sections (Registration Overview, Key Points, Academic Calendar dates for Fall 2026/Spring 2027, etc.) into a similar markdown format with the required headers.

## Known source conflicts
1. **Spring 2027 registration**: The Academic Calendar ([CAL-04](corpus/CAL-04.md)) says registration begins January 19, while the Key Dates page ([KEY-02](corpus/KEY-02.md)) says Registration Week is January 25-29.
2. **Fall pre-registration late fee**: The Academic Calendar's June 12 entry mentions an $85 fall pre-registration late fee "after August 27" while the August 20 entry says pre-registration closes August 20 with an $85 late fee.
