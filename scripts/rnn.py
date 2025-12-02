import os
import re
import json
import pickle
import random
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from docx import Document
import PyPDF2

class RealLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, num_layers=2, dropout=0.3):
        super(RealLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # LSTM layers
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, 
                           dropout=dropout, batch_first=True)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        init_range = 0.1
        self.embedding.weight.data.uniform_(-init_range, init_range)
        self.fc.weight.data.uniform_(-init_range, init_range)
        self.fc.bias.data.zero_()
    
    def forward(self, x, hidden=None):
        # x shape: (batch_size, sequence_length)
        batch_size = x.size(0)
        
        # Embedding
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        
        # LSTM
        lstm_out, hidden = self.lstm(embedded, hidden)  # (batch_size, seq_len, hidden_dim)
        
        # Only use the last output
        lstm_out = self.dropout(lstm_out[:, -1, :])  # (batch_size, hidden_dim)
        
        # Output layer
        output = self.fc(lstm_out)  # (batch_size, vocab_size)
        
        return output, hidden
    
    def init_hidden(self, batch_size):
        """Initialize hidden state"""
        weight = next(self.parameters()).data
        return (weight.new(self.num_layers, batch_size, self.hidden_dim).zero_(),
                weight.new(self.num_layers, batch_size, self.hidden_dim).zero_())

class LSTMTrainer:
    def __init__(self, vocab_size, device='cpu'):
        self.device = device
        self.model = RealLSTM(vocab_size).to(device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=2)
        
    def train_epoch(self, sequences, seq_length=10):
        self.model.train()
        total_loss = 0
        
        for sequence in sequences:
            if len(sequence) < seq_length + 1:
                continue
                
            # Create training pairs
            for i in range(len(sequence) - seq_length):
                # Input sequence
                input_seq = sequence[i:i + seq_length]
                # Target (next word)
                target = sequence[i + seq_length]
                
                # Convert to tensors
                input_tensor = torch.tensor(input_seq, dtype=torch.long).unsqueeze(0).to(self.device)
                target_tensor = torch.tensor([target], dtype=torch.long).to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                output, hidden = self.model(input_tensor)
                loss = self.criterion(output, target_tensor)
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()
                
                total_loss += loss.item()
        
        return total_loss / max(1, len(sequences))
    
    def predict_next_word(self, input_sequence, temperature=1.0):
        self.model.eval()
        with torch.no_grad():
            input_tensor = torch.tensor(input_sequence, dtype=torch.long).unsqueeze(0).to(self.device)
            output, hidden = self.model(input_tensor)
            
            # Apply temperature
            output = output / temperature
            probabilities = torch.softmax(output, dim=1)
            
            # Sample from distribution
            predicted_idx = torch.multinomial(probabilities, 1).item()
            
        return predicted_idx
    
    def predict_next_word_topk(self, input_sequence, top_k=5, temperature=1.0):
        self.model.eval()
        with torch.no_grad():
            input_tensor = torch.tensor(input_sequence, dtype=torch.long).unsqueeze(0).to(self.device)
            output, hidden = self.model(input_tensor)
            
            # Apply temperature
            output = output / temperature
            probabilities = torch.softmax(output, dim=1)
            
            # Get top k predictions
            top_probs, top_indices = torch.topk(probabilities, top_k)
            
            return [(idx.item(), prob.item()) for idx, prob in zip(top_indices[0], top_probs[0])]

class AdvancedLSTM:
    def __init__(self):
        self.vocab = {'<PAD>': 0, '<UNK>': 1, '<START>': 2, '<END>': 3}
        self.reverse_vocab = {0: '<PAD>', 1: '<UNK>', 2: '<START>', 3: '<END>'}
        self.vocab_size = 4
        self.trainer = None
        self.sequences = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

    def build_vocab(self, sequences):
        """Build vocabulary from sequences"""
        all_words = [word for seq in sequences for word in seq]
        word_freq = Counter(all_words)
        
        # Add words to vocab
        for word, freq in word_freq.items():
            if word not in self.vocab and freq >= 1:  # Include all words
                self.vocab[word] = self.vocab_size
                self.reverse_vocab[self.vocab_size] = word
                self.vocab_size += 1
        
        print(f"Vocabulary size: {self.vocab_size}")

    def sequences_to_indices(self, sequences):
        """Convert word sequences to index sequences"""
        indexed_sequences = []
        for seq in sequences:
            indexed_seq = []
            for word in seq:
                if word in self.vocab:
                    indexed_seq.append(self.vocab[word])
                else:
                    indexed_seq.append(self.vocab['<UNK>'])
            indexed_sequences.append(indexed_seq)
        return indexed_sequences

    def indices_to_words(self, indices):
        """Convert indices back to words"""
        words = []
        for idx in indices:
            if idx in self.reverse_vocab:
                words.append(self.reverse_vocab[idx])
            else:
                words.append('<UNK>')
        return words

    def train(self, sequences, epochs=10, seq_length=8):
        """Train the LSTM model"""
        if not sequences:
            return
            
        self.sequences = sequences
        self.build_vocab(sequences)
        indexed_sequences = self.sequences_to_indices(sequences)
        
        # Initialize trainer
        self.trainer = LSTMTrainer(self.vocab_size, self.device)
        
        # Training loop
        print("Training LSTM model...")
        for epoch in range(epochs):
            loss = self.trainer.train_epoch(indexed_sequences, seq_length)
            if epoch % 2 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}")

    def predict_completions(self, incomplete_sentence, top_k=3, max_length=15):
        """Generate multiple completions using the trained LSTM"""
        if not self.trainer:
            return ["Model not trained yet"] * top_k

        words = re.findall(r'\b\w+\b', incomplete_sentence.lower())
        if not words:
            return ["Please enter some text"] * top_k

        predictions = []
        
        for attempt in range(top_k * 2):
            if len(predictions) >= top_k:
                break
                
            # Convert input to indices
            input_indices = []
            for word in words[-6:]:  # Use last 6 words as context
                if word in self.vocab:
                    input_indices.append(self.vocab[word])
                else:
                    input_indices.append(self.vocab['<UNK>'])
            
            # Generate completion
            current_indices = input_indices.copy()
            temperature = 0.7 + (attempt * 0.1)  # Vary temperature for diversity
            
            for _ in range(max_length):
                if len(current_indices) < 3:
                    break
                    
                # Get next word prediction
                next_idx = self.trainer.predict_next_word(current_indices[-6:], temperature)
                current_indices.append(next_idx)
                
                # Stop if we generate end token or repeat too much
                if (next_idx == self.vocab.get('<END>', -1) or 
                    len(current_indices) > len(input_indices) + 10):
                    break
            
            # Convert back to words
            completion_words = self.indices_to_words(current_indices[len(input_indices):])
            completion_text = ' '.join([w for w in completion_words if w not in ['<PAD>', '<UNK>', '<START>', '<END>']])
            
            full_prediction = incomplete_sentence + ' ' + completion_text
            if completion_text.strip() and full_prediction not in predictions:
                predictions.append(full_prediction.strip())
        
        # Ensure we have enough predictions
        while len(predictions) < top_k:
            predictions.append(predictions[0] if predictions else incomplete_sentence + " [No completion]")
        
        return predictions[:top_k]

    def handle_mask_completion(self, text_with_mask):
        """Handle [MASK] replacements using LSTM"""
        if not self.trainer:
            return text_with_mask.replace('[MASK]', '[MODEL_NOT_TRAINED]')
        
        mask_pattern = r'\[MASK\]|___+'
        matches = list(re.finditer(mask_pattern, text_with_mask))
        
        if not matches:
            return self.predict_completions(text_with_mask, top_k=1)[0]
        
        result_text = text_with_mask
        for match in reversed(matches):
            start, end = match.start(), match.end()
            context_before = result_text[:start]
            context_words = re.findall(r'\b\w+\b', context_before.lower())[-6:]  # Use last 6 words
            
            if context_words:
                # Convert context to indices
                context_indices = []
                for word in context_words:
                    if word in self.vocab:
                        context_indices.append(self.vocab[word])
                    else:
                        context_indices.append(self.vocab['<UNK>'])
                
                # Predict next word
                if len(context_indices) >= 3:
                    predicted_idx = self.trainer.predict_next_word(context_indices)
                    predicted_word = self.reverse_vocab.get(predicted_idx, 'unknown')
                    result_text = result_text[:start] + predicted_word + result_text[end:]
                else:
                    result_text = result_text[:start] + 'unknown' + result_text[end:]
            else:
                result_text = result_text[:start] + 'the' + result_text[end:]
        
        return result_text

    def generate_story(self, starting_words=None, length=100):
        """Generate a story using the LSTM"""
        if not self.trainer:
            return "Please train the model first with a document."
        
        if starting_words is None:
            starting_words = ["the", "story", "begins"]
        
        # Convert starting words to indices
        input_indices = []
        for word in starting_words:
            if word in self.vocab:
                input_indices.append(self.vocab[word])
            else:
                input_indices.append(self.vocab['<UNK>'])
        
        story_indices = input_indices.copy()
        
        for i in range(length):
            if len(story_indices) < 3:
                break
                
            # Vary temperature for more interesting text
            temperature = 0.6 + (i * 0.005)
            next_idx = self.trainer.predict_next_word(story_indices[-6:], temperature)
            story_indices.append(next_idx)
            
            # Occasionally add sentence endings
            if i % 15 == 0 and i > 20:
                story_indices.append(self.vocab.get('.', self.vocab['<UNK>']))
        
        # Convert back to text
        story_words = self.indices_to_words(story_indices)
        story_text = ' '.join([w for w in story_words if w not in ['<PAD>', '<UNK>', '<START>', '<END>']])
        
        # Basic formatting
        sentences = re.split(r'[.!?]+', story_text)
        formatted_sentences = []
        for sent in sentences:
            sent = sent.strip()
            if sent:
                sent = sent[0].upper() + sent[1:] if sent else ""
                formatted_sentences.append(sent)
        
        return '. '.join(formatted_sentences) + '.' if formatted_sentences else story_text

class DocumentProcessor:
    def __init__(self):
        self.model = AdvancedLSTM()
        self.current_document = ""
        self.document_sentences = []
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 
            'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those', 'it'
        }

    def process_document(self, text, epochs=15):
        """Process document and train the LSTM model"""
        self.current_document = self._clean_text(text)
        self.document_sentences = self._split_into_sentences(self.current_document)
        
        if not self.current_document or len(self.current_document) < 50:
            return 0
        
        # Create training sequences
        sequences = []
        for sentence in self.document_sentences:
            words = self._tokenize(sentence)
            if len(words) >= 4:  # Need longer sequences for LSTM
                sequences.append(words)
        
        # Train the LSTM model
        if sequences:
            self.model.train(sequences, epochs=epochs)
        
        return len(sequences)

    def reconstruct_text(self, incomplete_text, top_k=3):
        """Text reconstruction using LSTM"""
        if not self.model.trainer:
            return ["Please upload a document first to train the model"] * top_k
        
        if re.search(r'\[MASK\]|___+', incomplete_text):
            completed = self.model.handle_mask_completion(incomplete_text)
            return [completed]
        else:
            return self.model.predict_completions(incomplete_text, top_k)

    def summarize_document(self):
        """Generate summary using extractive method"""
        if not self.current_document:
            return "No document available for summarization."
        
        sentences = self.document_sentences
        if len(sentences) <= 3:
            return self.current_document
        
        # Score sentences
        words = self._tokenize(self.current_document.lower())
        word_freq = Counter(words)
        
        scored_sentences = []
        for i, sentence in enumerate(sentences):
            sentence_words = self._tokenize(sentence.lower())
            content_words = [w for w in sentence_words if w not in self.stop_words]
            content_score = sum(word_freq.get(w, 0) for w in content_words)
            
            # Position bonus
            position_score = 3.0 if i == 0 else 2.0 if i == len(sentences) - 1 else 1.0
            length_score = min(len(sentence_words) / 20.0, 2.0)
            
            total_score = content_score + position_score + length_score
            scored_sentences.append((sentence, total_score, i))
        
        # Select top sentences
        max_sentences = min(max(3, len(sentences) // 3), 5)
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        top_sentences = [s[0] for s in scored_sentences[:max_sentences]]
        
        # Maintain order
        top_sentences_with_idx = [(idx, sent) for sent, score, idx in scored_sentences[:max_sentences]]
        top_sentences_with_idx.sort(key=lambda x: x[0])
        top_sentences_ordered = [sent for idx, sent in top_sentences_with_idx]
        
        summary = '. '.join(top_sentences_ordered)
        return summary + '.' if not summary.endswith('.') else summary

    def generate_story(self):
        """Generate story using LSTM"""
        if not self.model.trainer:
            return "Please upload a document first to train the model."
        
        if not self.document_sentences:
            return "No valid content found in the document."
        
        # Use document themes for starting point
        all_words = self._tokenize(self.current_document.lower())
        word_freq = Counter(all_words)
        theme_words = [word for word, freq in word_freq.most_common(15) 
                      if word not in self.stop_words and len(word) > 3]
        
        if theme_words:
            starting_words = random.sample(theme_words, min(3, len(theme_words)))
        else:
            starting_words = ["the", "document", "discusses"]
        
        return self.model.generate_story(starting_words, length=120)

    def analyze_style(self):
        """Analyze writing style"""
        if not self.current_document:
            return {"error": "No document available for analysis"}
        
        words = self._tokenize(self.current_document.lower())
        sentences = self.document_sentences
        
        word_count = len(words)
        sentence_count = len(sentences)
        avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0
        avg_word_length = sum(len(word) for word in words) / word_count if word_count > 0 else 0
        unique_words_ratio = (len(set(words)) / word_count) * 100 if word_count > 0 else 0
        
        readability = "Advanced" if avg_sentence_length > 20 else "Intermediate" if avg_sentence_length > 12 else "Basic"
        
        return {
            'word_count': word_count,
            'sentence_count': sentence_count,
            'avg_sentence_length': round(avg_sentence_length, 2),
            'avg_word_length': round(avg_word_length, 2),
            'vocabulary_richness': round(unique_words_ratio, 2),
            'readability': readability,
            'unique_words': len(set(words))
        }

    def generate_quiz(self):
        """Generate quiz questions"""
        if not self.current_document:
            return [{
                "question": "Please upload a document first.",
                "options": ["OK", "Upload", "Document"],
                "correct_answer": "Upload"
            }]
        
        valid_sentences = [s for s in self.document_sentences if len(self._tokenize(s)) >= 6]
        
        if len(valid_sentences) < 2:
            return [{
                "question": "Document too short for quiz.",
                "options": ["OK", "Try longer document"],
                "correct_answer": "Try longer document"
            }]
        
        questions = []
        used_sentences = set()
        all_words = self._tokenize(self.current_document.lower())
        word_freq = Counter(all_words)
        meaningful_words = [word for word, freq in word_freq.most_common(50)
                          if word not in self.stop_words and len(word) > 3]
        
        for _ in range(10):
            if len(questions) >= 5:
                break
                
            sentence = random.choice(valid_sentences)
            if sentence in used_sentences:
                continue
            used_sentences.add(sentence)
            
            words = sentence.split()
            if len(words) < 6:
                continue
            
            candidate_indices = []
            for i in range(1, len(words) - 1):
                word = words[i].lower().strip('.,!?;')
                if (word not in self.stop_words and len(word) > 3 and not word.isdigit()):
                    candidate_indices.append(i)
            
            if candidate_indices:
                blank_index = random.choice(candidate_indices)
                correct_answer = words[blank_index].strip('.,!?;')
                
                words[blank_index] = "______"
                question_text = ' '.join(words) + '?'
                
                # Generate wrong answers
                similar_words = [w for w in meaningful_words 
                               if w != correct_answer.lower() and abs(len(w) - len(correct_answer)) <= 2]
                
                if len(similar_words) >= 2:
                    wrong_answers = random.sample(similar_words[:10], 2)
                else:
                    wrong_answers = ['important', 'different'][:2]
                
                options = [correct_answer] + wrong_answers
                options = list(set(options))
                
                while len(options) < 3:
                    new_word = random.choice(meaningful_words) if meaningful_words else "unknown"
                    if new_word not in options:
                        options.append(new_word)
                
                options = options[:3]
                random.shuffle(options)
                
                questions.append({
                    "question": question_text,
                    "options": options,
                    "correct_answer": correct_answer
                })
        
        return questions if questions else [{
            "question": "Could not generate quiz questions.",
            "options": ["OK", "Try another document"],
            "correct_answer": "Try another document"
        }]

    def _clean_text(self, text):
        if not text:
            return ""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s.,!?;:()\-]', '', text)
        return text.strip()

    def _split_into_sentences(self, text):
        if not text:
            return []
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _tokenize(self, text):
        return re.findall(r'\b\w+\b', text.lower())

    def extract_text(self, file_path):
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.txt':
            return self._extract_txt(file_path)
        elif ext == '.pdf':
            return self._extract_pdf(file_path)
        elif ext == '.docx':
            return self._extract_docx(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def _extract_txt(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return self._clean_text(f.read())
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as f:
                return self._clean_text(f.read())

    def _extract_pdf(self, file_path):
        text = ""
        try:
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + " "
        except Exception as e:
            raise ValueError(f"Error reading PDF: {str(e)}")
        return self._clean_text(text)

    def _extract_docx(self, file_path):
        try:
            doc = Document(file_path)
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            return self._clean_text(text)
        except Exception as e:
            raise ValueError(f"Error reading DOCX: {str(e)}")