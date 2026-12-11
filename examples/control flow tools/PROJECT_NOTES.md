# control flow tools project notes

Use the project link to locate the saved graph. The note identifies what the
graph inspects, measures or demonstrates and what result to review.

| Project | Inspects or measures | Purpose and expected result |
| --- | --- | --- |
| [control_flow/control_flow.json](<control_flow/control_flow.json>) | Synthetic camera 1 and Synthetic camera 2 · Ticketed control flow | Compare the outputs of Inspect ordered frames, Grayscale branch, Blur branch. |
| [input_coordination/input_coordination.json](<input_coordination/input_coordination.json>) | Simulated PLC part counter and Synthetic left camera · Coordinated camera inputs | Join two synthetic camera images to a simulated PLC part counter by ticket. |
| [parallel_parts/parallel_parts.json](<parallel_parts/parallel_parts.json>) | 25 synthetic parts · Parallel inspection of 25 parts | Find 25 synthetic parts and run a reusable inspection around each part pose. |
| [queued_input/queued_input.json](<queued_input/queued_input.json>) | 25 synthetic parts · Queued image inspection | Place a FIFO image queue ahead of the 25-part parallel inspection. |
| [recipes/recipes.json](<recipes/recipes.json>) | Pattern training demo images · Ticketed recipes | Compare the outputs of Final ticket judgment, Recipe value or model, Threshold. |
| [ticket_results/ticket_results.json](<ticket_results/ticket_results.json>) | Ticket results and final judgment | Compare the outputs of Final ticket judgment, Only inspect passing images, Find contours. |
