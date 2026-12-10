# Text Classification

## Datasets

- Almeida, T., & Hidalgo, J. (2011). *SMS Spam Collection* [Data set]. UCI Machine Learning Repository. [DOI 10.24432/C5CC84](https://doi.org/10.24432/C5CC84).
- Kotzias, D. (2015). *Sentiment Labelled Sentences* [Data set]. UCI Machine Learning Repository. [DOI 10.24432/C57604](https://doi.org/10.24432/C57604).

## SMS Spam notebooks

1. [Explore the raw messages](SMS_Spam/01_sms_spam_load.ipynb)
2. [Clean the text and prepare the splits](SMS_Spam/02_sms_spam_preprocessing.ipynb)
3. [Compare spam classifiers](SMS_Spam/03_sms_spam_classifiers.ipynb)
4. [Choose a threshold for spam triage](SMS_Spam/04_sms_spam_triage.ipynb)

Run notebook 02 before 03 or 04. Settings live in [configs/sms_spam.toml](configs/sms_spam.toml).

## Sentiment notebooks

Dataset paper: Kotzias, D., Denil, M., de Freitas, N., & Smyth, P. (2015).
[From Group to Individual Labels Using Deep Features](https://doi.org/10.1145/2783258.2783380).

1. [Explore reviews by source](Sentiment_Labelled_Sentences/01_sentiment_load.ipynb)
2. [Clean the text and prepare the test splits](Sentiment_Labelled_Sentences/02_sentiment_preprocessing.ipynb)
3. [Classify reviews from known sources](Sentiment_Labelled_Sentences/03_sentiment_in_domain.ipynb)
4. [Evaluate on a held-out source](Sentiment_Labelled_Sentences/04_sentiment_cross_domain.ipynb)

Run notebook 02 before 03 or 04. Settings live in [configs/sentiment.toml](configs/sentiment.toml).
