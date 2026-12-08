# tuitella

Ask questions in plain English about a live video, and get typed answers with a probability for each, on your own machine.

Status: scaffold only. No code yet.

## Install

TODO: nothing to install yet.

## What it will do

- Take frames from a video file or a webcam.
- Keep a list of standing questions: yes/no, a choice from a list, or a count.
- Answer every question as frames arrive, with probabilities.
- Remember what it saw, so a question can be about earlier in the video.

## Why

Respan's Span-03 (announced December 2026) offers this as a hosted early-access service, with no weights or code published. tuitella is an independent rebuild from open models. It is not affiliated with Respan, and none of Respan's figures describe tuitella.

## Contributing: verification budget

- Build the whole batch, then check it once at the batch boundary. A batch is one capability family, about a day of work.
- Run only the checks that cover the changed batch. Do not repeat an unchanged suite.
- Put all generated test data in one temporary directory, at most 5,000 files and 500 MB, and delete it on success, failure or interrupt.
- Run one diagnostic batch per failure, naming two to four hypotheses before it runs.
- Add no process tooling until a feature it gates exists.
- Log anything over 50 MB or 1,000 files when it is created.
- Check with whoever holds the machine's GPU before loading a model. No paid GPU without the owner's yes.
