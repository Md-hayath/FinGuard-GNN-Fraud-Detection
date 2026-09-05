# Screenshots for the main README

The top-level `README.md` expects three images in this folder. To create them:

1. Start the dashboard:

   ```powershell
   .\.venv\Scripts\streamlit.exe run src\finguard\dashboard.py
   ```

   It opens at http://localhost:8501

2. Capture each view and save it here with the exact file name:

   | file name | what to capture |
   |---|---|
   | `dashboard-overview.png` | the **Overview** tab — the four metric cards at the top plus the score-distribution and fraud-over-time charts |
   | `alert-queue.png` | the **Alert queue** tab — the filters in the sidebar and the ranked table of flagged transactions |
   | `transaction-detail.png` | after picking a transaction in the dropdown — the neighbourhood graph, feature saliency, and riskiest-neighbours panels |

   On Windows: `Win + Shift + S` to snip, then paste into Paint and save as PNG,
   or use the Snipping Tool's "save" button directly.

3. Keep them reasonably sized (1200–1600 px wide is plenty). They'll show up in
   the README automatically once the files are here.
