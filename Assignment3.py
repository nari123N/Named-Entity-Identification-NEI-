import numpy as np
import nltk
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk import pos_tag
import string  # Import string for punctuation check
import tkinter as tk
from tkinter import ttk, messagebox

# NLTK resource downloads
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

stop_words = set(stopwords.words('english'))

# Load the CoNLL-2003 dataset
data = load_dataset("conll2003")
train_data = data['train']
test_data = data['test']

# Feature extraction function
def extract_features(word, pos, prev_word="", next_word=""):
    """Generate features for each word in the text."""
    features = [
        int(word.lower() in stop_words),  # Stop word
        int(word[0].isupper()),  # Starts with a capital letter
        int(word.isupper()),  # All uppercase
        int(is_noun(word)),  # Noun
        int(is_punctuation(word)),  # Punctuation
        len(word),  # Length of the word
        pos,  # Position in sentence
        int(prev_word[0].isupper()) if prev_word else 0,  # Previous word starts with capital
        int(next_word[0].isupper()) if next_word else 0  # Next word starts with capital
    ]
    return features

def is_noun(word):
    """Check if the word is a noun."""
    pos_tags = pos_tag([word])
    return pos_tags[0][1].startswith('NN')

def is_punctuation(word):
    """Check if the word is punctuation."""
    return all(char in string.punctuation for char in word)

def create_dataset(d):
    """Convert dataset into features and labels."""
    words = d['tokens']
    tags = d['ner_tags']

    features = []
    labels = []
    for sentence, tag_seq in zip(words, tags):
        for i, word in enumerate(sentence):
            prev_word = sentence[i-1] if i > 0 else ""
            next_word = sentence[i+1] if i < len(sentence) - 1 else ""
            pos = i
            feature_vector = extract_features(word, pos, prev_word, next_word)
            label = 1 if tag_seq[i] > 0 else 0  # 1 for entities, 0 for non-entities
            features.append(feature_vector)
            labels.append(label)

    return np.array(features), np.array(labels)

# Generate features and labels
X_train, y_train = create_dataset(train_data)
X_test, y_test = create_dataset(test_data)

# Model training
clf = make_pipeline(StandardScaler(), SVC(gamma='auto', kernel="linear", class_weight="balanced"))
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Print classification report
print(classification_report(y_test, y_pred))

# Confusion matrix plotting
def plot_confusion_matrix(cm):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Non-Entity", "Entity"], yticklabels=["Non-Entity", "Entity"])
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.show()

cm = confusion_matrix(y_test, y_pred)
plot_confusion_matrix(cm)

# Function to process raw text and annotate named entities
def annotate_text(text):
    words = text.split()
    annotated_text = []
    for i, word in enumerate(words):
        prev_word = words[i - 1] if i > 0 else ""
        next_word = words[i + 1] if i < len(words) - 1 else ""
        pos = i
        features = np.array([extract_features(word, pos, prev_word, next_word)])
        label = clf.predict(features)[0]
        
        if label == 1:  # Entity identified
            if i == 0 or clf.predict([extract_features(prev_word, pos - 1, "", word)])[0] == 0:
                annotated_text.append(f"{word}_B")  # Beginning of entity
            else:
                annotated_text.append(f"{word}_I")  # Inside entity
        else:
            annotated_text.append(word)
    
    return " ".join(annotated_text)

# GUI Implementation
class NERGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("NER Text Analyzer")
        self.root.geometry("600x400")
        
        # Main frame
        main_frame = ttk.Frame(root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Input section
        ttk.Label(main_frame, text="Input:", font=('Arial', 12)).grid(row=0, column=0, pady=10, sticky=tk.W)
        
        # Text input area
        self.text_input = tk.Text(main_frame, height=5, width=50)
        self.text_input.grid(row=1, column=0, columnspan=2, pady=5)
        
        # Process button
        ttk.Button(main_frame, text="Process", command=self.process_text).grid(row=2, column=0, pady=10)
        
        # Clear button
        ttk.Button(main_frame, text="Clear", command=self.clear_fields).grid(row=2, column=1, pady=10)
        
        # Output section
        ttk.Label(main_frame, text="Output:", font=('Arial', 12)).grid(row=3, column=0, pady=5, sticky=tk.W)
        
        # Output display area
        self.output_text = tk.Text(main_frame, height=5, width=50, state='disabled')
        self.output_text.grid(row=4, column=0, columnspan=2, pady=5)

    def process_text(self):
        """Process the input text and display output"""
        try:
            input_text = self.text_input.get("1.0", tk.END).strip()
            
            if not input_text:
                messagebox.showwarning("Warning", "Please enter some text to process.")
                return
            
            # Annotate text
            output = annotate_text(input_text)
            
            # Display output
            self.output_text.config(state='normal')
            self.output_text.delete("1.0", tk.END)
            self.output_text.insert("1.0", output)
            self.output_text.config(state='disabled')
            
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")

    def clear_fields(self):
        """Clear all input and output fields"""
        self.text_input.delete("1.0", tk.END)
        self.output_text.config(state='normal')
        self.output_text.delete("1.0", tk.END)
        self.output_text.config(state='disabled')

# Main execution
if __name__ == "__main__":
    root = tk.Tk()
    app = NERGUI(root)
    root.mainloop()
