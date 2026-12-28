# Skill: Ask and Research

Name: ask-and-research
Trigger: user asks a research question, asks what, why or how about a
topic, mentions news, prices or crypto research, or taps the Ask and
Research card.
Cost: 4 daily credits in this demo.
Languages: the answer follows the chosen chat language.

Approach, adapted from OpenDeepSearch (Sentient, Apache License 2.0):
plan, search, synthesise with sources. We adapt the approach in our
own code and credit the source. No OpenDeepSearch code is copied.

Steps:
1. Router splits the question into at most four sub-questions. This
   recursive task splitting is our clean-room implementation of a
   general idea. No ROMA code is used, because ROMA has no licence.
2. Serverless function searches for each sub-question when a search
   key is configured.
3. Model synthesises one answer in the chosen language, listing
   sources. Model tier follows credits spent, with hard caps.
4. With no key configured, a clearly labelled offline demo answer is
   returned from built-in data, so the demo never breaks.
5. Show a task receipt with proof hash.

Quality checks:
- Sources are listed, or the answer says plainly that it is demo mode.
- Question length, sub-question count, source count and response size
  are capped. Requests time out instead of hanging.
- Credits are spent only when an answer is delivered.
