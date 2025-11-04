import torch.nn as nn
from transformers import AutoModelForSequenceClassification

class DBERT(nn.Module):
    def __init__(self, pretrained_model_name, num_labels):
        super(DBERT, self).__init__()
        self.bert = AutoModelForSequenceClassification.from_pretrained(pretrained_model_name, num_labels=num_labels)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = self.dropout(output[1])
        logits = self.fc(pooled_output)
        return logits