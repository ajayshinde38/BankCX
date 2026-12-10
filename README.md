# BankCX for Vercel
An interactive banking customer experience dashboard for a synthetic portfolio. Open public/index.html in a browser to preview it offline.

## Publish
Extract the archive. For a manual deployment, drop the public folder (the one containing index.html) onto https://vercel.com/drop and choose Deploy. For Git deployments, commit this project to a repository and import it into Vercel. Select the folder containing vercel.json as the project root. The included configuration serves public without a build. No dependencies or environment variables are needed to serve the site.

## Data and inference
The demo includes 10,000 synthetic customer snapshots and 3,333 synthetic complaints. Transaction amounts from the original 100,000 transactions are aggregated per customer. Region, segment and observation month filter every screen. Logistic regression scores five scenario inputs using the trained scaler and coefficients. Complaint classification runs two fitted TF-IDF models in the browser. All assets are delivered to visitors; use synthetic data only. This static demo has no authentication, writeback or live bank connection.

## Verify and refresh
Run `node verify.cjs` in the project root to check all exported predictions and filtered view rendering. To refresh from the original BankCX MVP, run `python export_snapshot.py ../BankCX/data/bankcx.db` using that project's Python environment and a trusted SQLite snapshot with a fitted logistic-regression champion. Run the verifier before redeploying. It checks the bundled default dataset sizes. The pre-exported snapshot is included.
