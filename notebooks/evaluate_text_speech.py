from sklearn.metrics import f1_score

true_labels = ["search", "search", "recommend"]
pred_labels = ["search", "recommend", "recommend"]

print("Intent Classification F1:",
      f1_score(true_labels, pred_labels, average="macro"))

wer = 0.12
print("Speech WER:", wer)
