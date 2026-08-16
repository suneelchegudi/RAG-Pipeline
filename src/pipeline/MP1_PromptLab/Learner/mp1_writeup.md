# MP1 reflection

## 1) Which strategy won, and on what dimension?

The few-shot strategy won on accuracy in this run, with a mean of 2.9 out of 3 fields correct per snippet. Structured prompting was nearly tied at 2.8, while chain-of-thought and zero-shot were slightly behind. In terms of parse rate, all four strategies were perfect at 100%, which shows the extraction task was robust once the model was prompted clearly. Cost and latency differences were minor; the main advantage was accuracy, not efficiency.

## 2) What surprised you?

The biggest surprise was that zero-shot was not dramatically worse than the more engineered prompts. It was close to the others and still achieved a strong parse rate. This suggests that the task is straightforward enough that a crisp instruction can already do most of the work. Another surprise was that the structured approach did not clearly outperform few-shot, even though it included a persona and explicit schema; the extra instructions were helpful, but the worked examples seemed to matter slightly more.

## 3) For my capstone domain, which strategy would I reach for first?

For my capstone domain, I would start with a structured prompt and then add a few examples if the task is ambiguous or high-stakes. The structured strategy is easier to maintain, gives clearer output contracts, and is more reusable across prompt variations. In a production workflow, I would prefer the predictability of structured prompting, but I would still test a few-shot variant when there is a lot of label variety or edge cases.

## 4) If I had another day, what would I try next?

I would expand the evaluation to more examples and compare a second model such as gpt-4.1-mini or gpt-4o. I would also test stricter schema enforcement and a small set of edge-case prompts for ambiguous snippets like roles with missing years or roles that state range-based experience instead of a clear minimum. Finally, I would track a confusion matrix by field to see whether the model fails most often on company, role, or years_required so the prompts can be tuned more precisely.
