# Skill: Guard Check

Name: guard
Trigger: any proposed money action, such as stake, burn, pay or send.
In this demo the guard is a stub, because no money action is live yet.
Cost: 0 credits. The guard never charges the user.

Steps:
1. Receive the proposed action: type, amount, recipient, task.
2. Check the action type is allowed in the current phase.
3. Check the amount is inside the user spending limit.
4. Check recipient and task match what the user approved.
5. Approve, or block with a plain reason. Every decision is written
   into the task receipt.

Quality checks:
- The guard is independent of the content agents. A prompt injection
  in a document or web page cannot approve its own payment.
- In this demo, stake and burn are phase 2 preview only, so the guard
  blocks them with a clear message instead of pretending they ran.
