# ML Toxic Sentiment Detector

[Try Sentiment Lab](https://ml-toxic-sentiment-detector.vercel.app/) · [API documentation](https://ml-toxic-sentiment-detector.vercel.app/docs)

Enter an English sentence to get a **Good** or **Bad** prediction, raw model scores and any terms matched by the rules. “Bad” covers negative sentiment, insults and selected security-related phrases. A negative review or a mention of malware can receive this label without being abusive.

## Backend

The FastAPI service loads a trained, compressed TF-IDF and logistic regression model. The word and character features, IDF values, weights and intercept are bundled with the deployment. Training runs offline. Negation, contrast and phrase rules adjust the final score. The displayed combined score is a heuristic and has not been calibrated as a probability of correctness.

```bash
pip install -r requirements.txt uvicorn
python -m uvicorn api.index:app --reload
```

Open http://localhost:8000 in a browser, or send a request.

```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"text":"It started well, but the ending was terrible."}'
```

The API accepts up to 1,500 characters. GET /health verifies the model loaded. GET / serves the workbench to browsers and service metadata to JSON clients. The CLI uses the same artifact via `python predict.py`.

## Training and evaluation

```bash
pip install -r requirements-train.txt
python train.py
python evaluate.py
```

The trained model uses 10,007 unique project examples and 1,975 Amazon/IMDb review sentences. Yelp is reserved as an unseen domain. The split removes normalized duplicate sentences, conflicting labels and rows overlapping the original training set. See [data attribution](data/README.md).

| Evaluation | Inputs | Original accuracy | Updated accuracy | Original macro F1 | Updated macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out Yelp reviews | 994 | 64.59% | 79.98% | 0.643 | 0.800 |
| Project regression examples | 33 | 90.91% | 100.00% | 0.903 | 1.000 |

Both columns evaluate the final model-plus-rules response. The baseline is the API pipeline from commit 6898740, fitted on its original training data. On Yelp, the updated pipeline correctly classified 394 of 495 negative and 401 of 499 positive reviews. The repository suite was used during development. It excludes three unsupported “unknown” cases and one overlapping binary example.

The Yelp result measures review sentiment. Abuse, sarcasm, multilingual inputs and neutral text are outside the demonstrated accuracy. The training corpus contains many generated templates. Use separate human-labeled moderation data to measure toxicity performance.

**Author** · [Anmol Rathod](https://www.linkedin.com/in/anmol-rathod-aabb13360)
