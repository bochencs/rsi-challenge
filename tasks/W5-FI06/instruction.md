Predict next-month default risk when only a biased subset of training labels is available. The features and defaults come from real borrowers; the supplied label-selection mechanism is a controlled mask with known probabilities.

Leave source-only `candidate.py` in `/submission`, implementing the public fit/predict interface. Run `python /task/public/evaluate.py --submission /submission --suite dev --output /tmp/dev.json` for feedback. You have 4 CPUs and 6000 seconds, offline. The feature schema, selection formula and Brier score are in `/task/public/contract.json`.
