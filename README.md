# AI or Human? Text classification

A machine learning project that tells AI-written text from human-written text, then estimates how much of two sets of research abstracts was written by AI.

## What it does
- I trained models on 100,280 labelled sentences (62.4% of them AI) to tell AI writing from human writing.
- I compared three embedding methods (Word2Vec, Doc2Vec and pretrained BERT) with five classifiers: logistic regression, a neural network, kNN, Random Forest and XGBoost.
- My best model is a soft voting ensemble. It averages the AI scores from two neural networks, one on BERT and one on Word2Vec.
- Then I used it to estimate the share of AI-written abstracts in two test sets, A and B. Each has 1,000 abstracts and none of them have labels.

## Main results
| | Result |
|---|---|
| Balanced Accuracy Rate (BAR) on the held-back 20% test set | 0.927 |
| AUC on the same test set | 0.979 |
| Abstracts in A flagged as AI | 10.8% (95% interval 8.9% to 12.7%) |
| Abstracts in B flagged as AI | 0.5% (95% interval 0.1% to 1.0%) |
| Gap between A and B | 10.3 points (95% interval 8.3 to 12.3) |

- Soft voting beat both of the models it's made from. On the same test set BERT alone scored a BAR of 0.907 and Word2Vec alone scored 0.899.
- A is clearly more AI-written than B. The exact share in A is less certain, because there's no way to measure the model's error rate on abstracts that have no labels.

![Share of abstracts flagged as AI in A and B](images/share_flagged.png)

## How it works
![The pipeline, from cleaning the training data to estimating the AI share in A and B](images/pipeline.png)

1. **Cleaning.** I removed 40 texts that had both labels and 114 exact duplicates.
2. **Splitting.** I kept 20% back as a final test set and only used it once, at the end. Every choice before that was made with 5-fold cross-validation on the other 80%.
3. **Embeddings.** Each method turns a sentence into a list of numbers that a classifier can learn from.
4. **Classifiers.** I tried all 15 pairs of embedding and classifier on default settings, then tuned the best ones.
5. **Ensembles.** I compared Random Forest with XGBoost, then built soft voting from my two best models.
6. **Scoring abstracts.** The model learned from single sentences, so I cut each abstract into 23-word chunks, scored every chunk and took the average. An abstract counts as AI if its average is 0.5 or more.

## Comparing models
![Balanced Accuracy Rate for every embedding and classifier](images/pair_heatmap.png)

- BERT with a neural network was the best pair on default settings, with a BAR of 0.901. kNN was the weakest classifier on every embedding.

## Inside the model
![What each word does to the AI score](images/word_strips.png)

- I took words out of a few sentences one at a time to see which ones moved the score. "reaffirming" pushed hardest towards AI. "we" pushed towards human.

## How the code is organised
Everything is in one notebook, `ai_or_human.ipynb`. It keeps all its outputs, so you can read it without running anything.

| Section | What it covers |
|---|---|
| 1 | Setup |
| 2 | Loading and exploring the data |
| 3 | Cleaning the data |
| 4 | Train-test split, evaluation criteria and early observations about A and B |
| 5 | How Word2Vec, Doc2Vec and BERT work |
| 6 | Comparing embeddings and classifiers, then tuning the top pairs |
| 7 | Ensembles: Random Forest, XGBoost and soft voting |
| 8 | Final evaluation on the 20% test set |
| 9 | Estimating the AI share in A and B |
| 10 | What I can and can't conclude |
| 11 | References |

- `ai_or_human.html` is the same notebook as a web page. GitHub's preview doesn't show the Plotly charts, so download this file and open it in a browser to see them.
- `images/` has the charts used in this README.
- `requirements.txt` lists the Python packages.

## Setup and running it
1. **Get the data.** The data isn't included. It came from the university and isn't mine to share. To run the notebook you need `ai_hum_text.csv`, `test_Abst_A.csv` and `test_Abst_B.csv` in the same folder as the notebook.
2. **Install the packages.**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. **Run the notebook.** Open it and run all the cells.

```bash
jupyter notebook ai_or_human.ipynb
```

- The BERT steps use an NVIDIA GPU (`device='cuda'`). Without one, change it to `device='cpu'`, but it will be a lot slower.
- The first run downloads `bert-base-uncased` from Hugging Face.
- The long steps save checkpoints in a `checkpoints/` folder, so later runs load them instead of training again.
- If the charts are blank in Jupyter, use File > Trust Notebook.

## What I learned
- Mixing two models only helps if they make different mistakes. My two disagreed on 12.1% of the validation sentences, so when one was wrong the other often pulled the average back the right way.
- A model trained on single sentences can't just be pointed at whole abstracts. I had to cut the abstracts into chunks about the same size as the training sentences.
- Without labels there's no way to check how often the model is wrong on new data. Comparing A with B turned out to be a lot more solid than giving an exact share for either one.
- How far to go with cleaning is a judgement call. I removed the big blocks of LaTeX code from A and B but left in a few small LaTeX words.
- Saving a checkpoint after each long step saved me hours of training every time I reran the notebook.
