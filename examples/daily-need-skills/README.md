# Daily-Need Skill Pack Example

A second example beside officeqa, showing the EvoSkill skill pattern on daily-need tasks instead of a document benchmark.

OfficeQA proves skills on Treasury bulletin questions. This pack proves the same pattern where most people actually need AI help: building a CV, writing an application letter, explaining an exam topic, researching a question with sources, and a guard check that stands before any money action.

## What is included

```
examples/daily-need-skills/
  skills/
    cv-builder/SKILL.md
    application-letter/SKILL.md
    exam-explainer/SKILL.md
    ask-and-research/SKILL.md
    guard-check/SKILL.md
  data/
    sample_tasks.csv
  README.md
```

Each skill is a plain folder with a trigger, steps and quality checks, following the reusable skill folder pattern. The cards come from Sabi, an open source daily-need AI chat built in Lagos, live at https://asksabi.vercel.app/ with code at https://github.com/Goodluckigweze/sabi. No product code is included, only the skill cards and sample tasks, so the example stays self-contained. The cards are offered under Apache-2.0 to match EvoSkill.

## Sample tasks

`data/sample_tasks.csv` holds ten tasks, two per skill. Expected output properties are listed instead of exact text, since good CVs and letters vary. That makes the pack usable as a small benchmark for evolution runs on a laptop.

## Rules worth keeping in review

- CV and letter skills never invent experience or qualifications. Entry level is stated plainly when the user has none.
- Research answers list sources, or say plainly when they cannot.
- The guard is independent of the content agents. A prompt injection in a document or web page cannot approve its own payment.
