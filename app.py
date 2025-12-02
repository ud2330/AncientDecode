import os
import re
import json
import random
import traceback
import shutil
from collections import Counter, defaultdict
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from werkzeug.utils import secure_filename

# OCR imports
import cv2
import numpy as np
from PIL import Image
import pytesseract
import requests

# Document processing imports
from docx import Document
import PyPDF2

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# -------------------------
# File upload configurations
# -------------------------
STATIC_UPLOAD_DIR = os.path.join("static", "uploads")
DOC_UPLOAD_DIR = os.path.join("uploads")
os.makedirs(STATIC_UPLOAD_DIR, exist_ok=True)
os.makedirs(DOC_UPLOAD_DIR, exist_ok=True)

app.config['UPLOAD_FOLDER'] = DOC_UPLOAD_DIR
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

# Data directories
DATA_DIR = os.path.join("data", "training_corpus")
MODEL_DIR = os.path.join("models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Gemini API key
GEMINI_API_KEY = "AIzaSyDfPvrvkteUp0ZdA3ppinkvFXGobFuY658"

# -------------------------
# OCR Functions (EXACTLY AS PROVIDED - NO CHANGES)
# -------------------------

def autodetect_tesseract():
    candidates = [
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract"
    ]
    for p in candidates:
        if p and os.path.exists(p):
            pytesseract.pytesseract.tesseract_cmd = p
            return p
    return ""

tpath = autodetect_tesseract()
if tpath:
    print("[INFO] Tesseract binary:", tpath)
else:
    print("[WARN] Tesseract not found. OCR may fail.")

def adaptive_binarize(img_gray):
    img = cv2.equalizeHist(img_gray)
    bin_img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY, 35, 10)
    if np.mean(bin_img) < 127:
        bin_img = 255 - bin_img
    return bin_img

def crop_black_border(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    _, th = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img
    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    if w * h < 0.3 * img.shape[0] * img.shape[1]:
        return img
    return img[y:y+h, x:x+w]

def estimate_deskew_angle(bin_img):
    edges = cv2.Canny(bin_img, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80,
                            minLineLength=max(10, bin_img.shape[1]//3), maxLineGap=20)
    if lines is None:
        return 0.0
    angles = []
    for l in lines[:,0]:
        x1,y1,x2,y2 = l
        ang = np.degrees(np.arctan2(y2-y1, x2-x1))
        if -20 < ang < 20:
            angles.append(ang)
    return float(np.median(angles)) if angles else 0.0

def deskew(img, angle):
    if abs(angle) < 0.1:
        return img
    h,w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    return cv2.warpAffine(img, M, (w,h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def run_hybrid_ocr(image_path):
    color = cv2.imread(image_path)
    if color is None:
        raise FileNotFoundError(image_path)
    color = crop_black_border(color)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    thr = adaptive_binarize(gray)
    angle = estimate_deskew_angle(thr)
    gray_ds = deskew(gray, angle)
    refined = adaptive_binarize(gray_ds)
    pil = Image.fromarray(refined)
    raw = pytesseract.image_to_string(pil, lang="tam", config="--oem 1 --psm 6")
    return (raw or "").strip()

def normalize_tamil_text(text):
    if not text:
        return ""
    ARCHAIC_TO_MODERN = {"ऽ": "", "।": ".", "॥": ".", "–": "-", "—": "-", "ſ": "ச", "௳": "ம்", "ﬀ": "ஃ"}
    for k,v in ARCHAIC_TO_MODERN.items():
        text = text.replace(k,v)
    text = re.sub(r"[0-9]+", " ", text)
    text = re.sub(r"[\u0000-\u007F]", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    return text.strip(" .,:;|-")

def call_gemini_with_prompt(ocr_text: str):
    if not GEMINI_API_KEY or not ocr_text:
        return "(Gemini disabled)", "(Gemini disabled)"

    prompt = f"""
# Task
You are a specialized linguistic model designed to process and normalize ancient or damaged Tamil text, 
such as that from palm leaf manuscripts. Your primary goal is to convert broken, OCR-scanned Tamil text 
into a coherent and grammatically correct form, and then translate it accurately into English.

# Input
OCR Text:
{ocr_text}

# Process Steps
1. Text Cleaning
2. Reconstruction
3. Normalization
4. Translation

# Output Format
Return the result strictly as a JSON object with two keys:
- "corrected_tamil": string
- "english_translation": string
"""

    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": GEMINI_API_KEY
    }
    data = {
        "contents": [{"parts": [{"text": prompt}]}]
    }

    try:
        resp = requests.post(url, headers=headers, json=data)
        resp.raise_for_status()
        result = resp.json()
        raw_text = result['candidates'][0]['content']['parts'][0]['text']

        try:
            parsed = json.loads(raw_text)
            return parsed.get("corrected_tamil", "(parse error)"), parsed.get("english_translation", "(parse error)")
        except Exception:
            match = re.search(r"\{.*\}", raw_text, re.S)
            if match:
                parsed = json.loads(match.group(0))
                return parsed.get("corrected_tamil", "(parse error)"), parsed.get("english_translation", "(parse error)")

        return "(parse error)", "(parse error)"
    except Exception as e:
        print("Gemini API error:", e)
        return "(API error)", "(API error)"

# -------------------------
# LSTM Model Classes (EXACTLY AS PROVIDED - NO CHANGES)
# -------------------------

class AdvancedLSTM:
    def __init__(self):
        self.training_corpus = []
        self.word_frequencies = Counter()
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.bigrams = defaultdict(Counter)
        self.trigrams = defaultdict(Counter)
        self.context_weights = defaultdict(Counter)
        self.word_contexts = defaultdict(list)
        self.sentence_starters = []

    def train(self, sequences):
        """Train the model on sequences of words"""
        if not sequences:
            return
            
        self.training_corpus = sequences
        
        # Build vocabulary and frequency counts
        all_words = [word for seq in sequences for word in seq]
        self.word_frequencies = Counter(all_words)
        
        # Create word mappings
        unique_words = list(self.word_frequencies.keys())
        self.word_to_idx = {word: idx for idx, word in enumerate(unique_words)}
        self.idx_to_word = {idx: word for idx, word in enumerate(unique_words)}
        
        # Build n-grams and context information
        self._build_ngrams(sequences)
        self._build_context_weights(sequences)
        self._build_word_contexts(sequences)
        self._build_sentence_starters(sequences)

    def _build_ngrams(self, sequences):
        """Build bigram and trigram models"""
        self.bigrams = defaultdict(Counter)
        self.trigrams = defaultdict(Counter)
        
        for sequence in sequences:
            # Build bigrams
            for i in range(len(sequence) - 1):
                current_word = sequence[i]
                next_word = sequence[i + 1]
                self.bigrams[current_word][next_word] += 1
            
            # Build trigrams
            for i in range(len(sequence) - 2):
                context = (sequence[i], sequence[i + 1])
                next_word = sequence[i + 2]
                self.trigrams[context][next_word] += 1

    def _build_context_weights(self, sequences):
        """Build context weight matrices for better predictions"""
        self.context_weights = defaultdict(Counter)
        
        for sequence in sequences:
            for i, word in enumerate(sequence):
                # Consider words before and after
                if i > 0:
                    prev_word = sequence[i - 1]
                    self.context_weights[word][prev_word] += 1
                if i < len(sequence) - 1:
                    next_word = sequence[i + 1]
                    self.context_weights[word][next_word] += 1

    def _build_word_contexts(self, sequences):
        """Build word context information for diverse predictions"""
        self.word_contexts = defaultdict(list)
        
        for sequence in sequences:
            for i, word in enumerate(sequence):
                context = []
                if i > 0:
                    context.append(sequence[i - 1])
                if i < len(sequence) - 1:
                    context.append(sequence[i + 1])
                self.word_contexts[word].extend(context)

    def _build_sentence_starters(self, sequences):
        """Build list of common sentence starters"""
        starters = []
        for sequence in sequences:
            if len(sequence) >= 2:
                starters.append(tuple(sequence[:2]))
        self.sentence_starters = list(set(starters))

    def predict_next_word(self, context_words, avoid_words=None, diversity=1.0):
        """Predict the next word given context words with diversity control"""
        if avoid_words is None:
            avoid_words = set()
            
        if not context_words:
            return self._get_weighted_random_word(avoid_words, diversity)
        
        candidates = Counter()
        last_word = context_words[-1] if context_words else None
        last_two = tuple(context_words[-2:]) if len(context_words) >= 2 else None
        
        # 1. Try trigram first (most specific)
        if last_two and last_two in self.trigrams:
            for word, count in self.trigrams[last_two].items():
                if word not in avoid_words:
                    weight = count * (3.0 / diversity)
                    candidates[word] += weight
        
        # 2. Try bigram
        if last_word and last_word in self.bigrams:
            for word, count in self.bigrams[last_word].items():
                if word not in avoid_words and word not in candidates:
                    weight = count * (2.0 / diversity)
                    candidates[word] += weight
        
        # 3. Use context weights
        if last_word and last_word in self.context_weights:
            for word, count in self.context_weights[last_word].items():
                if word not in avoid_words and word not in candidates:
                    weight = count * (1.5 / diversity)
                    candidates[word] += weight
        
        # 4. Fallback to word frequency with context consideration
        if not candidates:
            return self._get_weighted_random_word(avoid_words, diversity)
        
        # Select candidate based on weights with some randomness for diversity
        return self._select_candidate_with_diversity(candidates, diversity)

    def _select_candidate_with_diversity(self, candidates, diversity):
        """Select candidate with diversity consideration"""
        if not candidates:
            return "the"
            
        if diversity <= 1.0:
            # Low diversity: pick the best candidate
            return max(candidates.items(), key=lambda x: x[1])[0]
        else:
            # Higher diversity: random selection weighted by scores
            words, weights = zip(*candidates.items())
            weights = np.array(weights, dtype=float)
            weights = weights ** (1.0 / diversity)  # Adjust for diversity
            weights = weights / weights.sum()  # Normalize
            return np.random.choice(words, p=weights)

    def _get_weighted_random_word(self, avoid_words=None, diversity=1.0):
        """Get a random word weighted by frequency, avoiding certain words"""
        if avoid_words is None:
            avoid_words = set()
            
        available_words = [(word, freq) for word, freq in self.word_frequencies.items() 
                          if word not in avoid_words]
        
        if not available_words:
            return "the"
        
        words, freqs = zip(*available_words)
        freqs = np.array(freqs, dtype=float)
        freqs = freqs ** (1.0 / diversity)
        freqs = freqs / freqs.sum()
        
        return np.random.choice(words, p=freqs)

    def predict_completions(self, incomplete_sentence, top_k=3):
        """Generate multiple completions for an incomplete sentence"""
        words = re.findall(r'\b\w+\b', incomplete_sentence.lower())
        if not words or not self.training_corpus:
            return ["Please upload and train with documents first"] * top_k

        predictions = []
        used_completions = set()
        
        # Try to generate diverse predictions with different strategies
        for attempt in range(top_k * 3):
            if len(predictions) >= top_k:
                break
                
            current_words = words.copy()
            avoid_words = set(words)
            diversity = 1.0 + (attempt * 0.5)  # Increase diversity for later attempts
            
            # Generate completion with variable length
            max_additional_words = random.randint(4, 12)
            for step in range(max_additional_words):
                if len(current_words) < 2:
                    next_word = self._get_weighted_random_word(avoid_words, diversity)
                else:
                    next_word = self.predict_next_word(
                        current_words[-2:], avoid_words, diversity
                    )
                
                # Stop conditions
                if (next_word in current_words[-3:] and len(current_words) > len(words) + 2):
                    break
                if next_word in ['.', '!', '?'] and len(current_words) > len(words) + 1:
                    current_words.append(next_word)
                    break
                    
                current_words.append(next_word)
                avoid_words.add(next_word)
            
            completion_text = ' '.join(current_words[len(words):])
            full_prediction = incomplete_sentence + ' ' + completion_text
            
            # Only add if it's meaningfully different and makes sense
            if (completion_text.strip() and 
                completion_text not in used_completions and
                len(completion_text.split()) >= 2):
                predictions.append(full_prediction.strip())
                used_completions.add(completion_text)
        
        # Ensure we have exactly top_k predictions
        while len(predictions) < top_k:
            if predictions:
                # Create variation of existing prediction
                base_pred = predictions[0]
                base_words = base_pred.split()
                if len(base_words) > len(words) + 3:
                    # Replace last few words
                    new_end = [self._get_weighted_random_word(set(base_words), 2.0) 
                              for _ in range(2)]
                    variation = ' '.join(base_words[:-2] + new_end)
                    if variation not in used_completions:
                        predictions.append(variation)
                        used_completions.add(variation)
                    else:
                        break
                else:
                    break
            else:
                predictions.append(incomplete_sentence + " [Need more training data]")
                break
        
        return predictions[:top_k]

    def handle_mask_completion(self, text_with_mask):
        """Handle [MASK] or ___ replacements in text"""
        mask_pattern = r'\[MASK\]|___+'
        matches = list(re.finditer(mask_pattern, text_with_mask))
        
        if not matches:
            return self.predict_completions(text_with_mask, top_k=1)[0]
        
        result_text = text_with_mask
        for match in reversed(matches):
            start, end = match.start(), match.end()
            context_before = result_text[:start]
            context_words = re.findall(r'\b\w+\b', context_before.lower())
            
            if context_words:
                predicted_word = self.predict_next_word(context_words[-2:])
                result_text = result_text[:start] + predicted_word + result_text[end:]
            else:
                result_text = result_text[:start] + 'the' + result_text[end:]
        
        return result_text

    def generate_coherent_story(self, starting_words=None, length=100):
        """Generate a coherent story using document patterns"""
        if not self.training_corpus:
            return "Model needs training data."
        
        if starting_words is None:
            if self.sentence_starters:
                starting_words = list(random.choice(self.sentence_starters))
            else:
                starting_words = ["the", "story"]
        
        story_words = starting_words.copy()
        sentence_count = 0
        
        for i in range(length):
            if len(story_words) < 2:
                next_word = self._get_weighted_random_word()
            else:
                # Vary diversity to create natural flow
                diversity = 1.2 + (i * 0.01)
                next_word = self.predict_next_word(story_words[-2:], diversity=diversity)
            
            story_words.append(next_word)
            
            # Track sentence endings
            if next_word in ['.', '!', '?']:
                sentence_count += 1
                # Occasionally start new sentence with proper starter
                if sentence_count % 3 == 0 and self.sentence_starters:
                    new_starter = list(random.choice(self.sentence_starters))
                    story_words.extend(new_starter)
            
            # Natural stopping point
            if sentence_count >= 5 and i > length * 0.7:
                break
        
        # Format the story properly
        story_text = ' '.join(story_words)
        # Basic sentence capitalization
        sentences = re.split(r'[.!?]+', story_text)
        formatted_sentences = []
        for sent in sentences:
            sent = sent.strip()
            if sent:
                # Capitalize first letter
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

    def process_document(self, text):
        """Process document text and train the model"""
        self.current_document = self._clean_text(text)
        self.document_sentences = self._split_into_sentences(self.current_document)
        
        if not self.current_document or len(self.current_document) < 50:
            return 0
        
        # Create training sequences from sentences
        sequences = []
        for sentence in self.document_sentences:
            words = self._tokenize(sentence)
            if len(words) >= 3:
                sequences.append(words)
        
        # Train the model
        if sequences:
            self.model.train(sequences)
        
        return len(sequences)

    def reconstruct_text(self, incomplete_text, top_k=3):
        """Main reconstruction interface"""
        if not self.model.training_corpus:
            return ["Please upload a document first to train the model"] * top_k
        
        # Check for mask patterns
        if re.search(r'\[MASK\]|___+', incomplete_text):
            completed = self.model.handle_mask_completion(incomplete_text)
            return [completed]
        else:
            return self.model.predict_completions(incomplete_text, top_k)

    def summarize_document(self):
        """Generate comprehensive summary of the document"""
        if not self.current_document:
            return "No document available for summarization."
        
        sentences = self.document_sentences
        if len(sentences) <= 3:
            return self.current_document
        
        # Extract key sentences using multiple criteria
        words = self._tokenize(self.current_document.lower())
        word_freq = Counter(words)
        
        scored_sentences = []
        for i, sentence in enumerate(sentences):
            sentence_words = self._tokenize(sentence.lower())
            if not sentence_words:
                continue
                
            # Calculate multiple scores
            # 1. Content score (important words)
            content_words = [w for w in sentence_words if w not in self.stop_words]
            content_score = sum(word_freq.get(w, 0) for w in content_words)
            
            # 2. Position score (first and last sentences are often important)
            position_score = 1.0
            if i == 0:  # First sentence
                position_score = 3.0
            elif i == len(sentences) - 1:  # Last sentence
                position_score = 2.0
            elif i < 3:  # Early sentences
                position_score = 1.5
            
            # 3. Length score (medium length sentences are often good summaries)
            length_score = min(len(sentence_words) / 25.0, 2.0)
            
            # 4. Keyword score (sentences with unique important words)
            unique_score = len([w for w in content_words if word_freq.get(w, 0) > 2])
            
            total_score = content_score + position_score + length_score + unique_score
            scored_sentences.append((sentence, total_score, i))
        
        # Select top sentences (about 30% of original or max 5 sentences)
        max_summary_sentences = min(max(3, len(sentences) // 3), 5)
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        top_sentences = [s[0] for s in scored_sentences[:max_summary_sentences]]
        
        # Reorder to maintain document flow
        top_sentences_with_idx = [(idx, sent) for sent, score, idx in scored_sentences[:max_summary_sentences]]
        top_sentences_with_idx.sort(key=lambda x: x[0])
        top_sentences_ordered = [sent for idx, sent in top_sentences_with_idx]
        
        summary = '. '.join(top_sentences_ordered)
        if not summary.endswith('.'):
            summary += '.'
            
        return summary

    def generate_story(self):
        """Generate a proper story based on document content and themes"""
        if not self.model.training_corpus:
            return "Please upload a document first to generate stories."
        
        if not self.document_sentences:
            return "No valid content found in the document."
        
        # Analyze document themes to guide story generation
        all_words = self._tokenize(self.current_document.lower())
        word_freq = Counter(all_words)
        theme_words = [word for word, freq in word_freq.most_common(20) 
                      if word not in self.stop_words and len(word) > 3]
        
        # Use document sentences as inspiration
        inspiration_sentences = random.sample(self.document_sentences, 
                                            min(5, len(self.document_sentences)))
        
        # Start with a compelling beginning inspired by the document
        if inspiration_sentences:
            start_sentence = random.choice(inspiration_sentences)
            start_words = self._tokenize(start_sentence)[:4]
        else:
            start_words = ["the", "story", "begins"]
        
        # Generate coherent story using the model
        story = self.model.generate_coherent_story(start_words, length=120)
        
        # Ensure the story has proper ending
        if not story.strip().endswith(('.', '!', '?')):
            story += '.'
        
        return story

    def analyze_style(self):
        """Analyze writing style of the document"""
        if not self.current_document:
            return {"error": "No document available for analysis"}
        
        words = self._tokenize(self.current_document.lower())
        sentences = self.document_sentences
        
        # Basic statistics
        word_count = len(words)
        sentence_count = len(sentences)
        avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0
        avg_word_length = sum(len(word) for word in words) / word_count if word_count > 0 else 0
        
        # Vocabulary analysis
        unique_words = set(words)
        vocabulary_richness = (len(unique_words) / word_count) * 100 if word_count > 0 else 0
        
        # Readability assessment
        if avg_sentence_length > 20:
            readability = "Advanced"
        elif avg_sentence_length > 12:
            readability = "Intermediate" 
        else:
            readability = "Basic"
        
        # Common words analysis
        common_words = [word for word, freq in Counter(words).most_common(10) 
                       if word not in self.stop_words]
        
        return {
            'word_count': word_count,
            'sentence_count': sentence_count,
            'avg_sentence_length': round(avg_sentence_length, 2),
            'avg_word_length': round(avg_word_length, 2),
            'vocabulary_richness': round(vocabulary_richness, 2),
            'readability': readability,
            'unique_words': len(unique_words),
            'common_themes': common_words[:5]
        }

    def generate_quiz(self):
        """Generate proper quiz questions from document content"""
        if not self.current_document:
            return [{
                "question": "Please upload a document first.",
                "options": ["OK", "Upload", "Document"],
                "correct_answer": "Upload"
            }]
        
        valid_sentences = [s for s in self.document_sentences 
                          if len(self._tokenize(s)) >= 6]
        
        if len(valid_sentences) < 2:
            return [{
                "question": "Document too short for quiz generation.",
                "options": ["OK", "Try longer document"],
                "correct_answer": "Try longer document"
            }]
        
        questions = []
        used_sentences = set()
        all_words = self._tokenize(self.current_document.lower())
        word_freq = Counter(all_words)
        
        # Get meaningful words for wrong answers
        meaningful_words = [word for word, freq in word_freq.most_common(50)
                          if word not in self.stop_words and len(word) > 3]
        
        for attempt in range(10):  # Try to generate 5 good questions
            if len(questions) >= 5:
                break
                
            sentence = random.choice(valid_sentences)
            if sentence in used_sentences:
                continue
            used_sentences.add(sentence)
            
            words = sentence.split()
            if len(words) < 6:
                continue
            
            # Find good words to replace (not first/last, meaningful)
            candidate_indices = []
            for i in range(1, len(words) - 1):
                word = words[i].lower().strip('.,!?;')
                if (word not in self.stop_words and 
                    len(word) > 3 and 
                    not word.isdigit()):
                    candidate_indices.append(i)
            
            if candidate_indices:
                blank_index = random.choice(candidate_indices)
                correct_answer = words[blank_index].strip('.,!?;')
                
                # Create question
                words[blank_index] = "______"
                question_text = ' '.join(words)
                if not question_text.endswith('?'):
                    question_text += '?'
                
                # Generate plausible wrong answers
                wrong_answers = []
                
                # Strategy 1: Similar frequency words
                similar_words = [w for w in meaningful_words 
                               if w != correct_answer.lower() and 
                                  abs(len(w) - len(correct_answer)) <= 2]
                
                # Strategy 2: Context-based wrong answers
                if correct_answer.lower() in self.model.word_contexts:
                    context_words = self.model.word_contexts[correct_answer.lower()]
                    context_candidates = [w for w in context_words 
                                        if w != correct_answer.lower() and len(w) > 2]
                    similar_words.extend(context_candidates)
                
                # Remove duplicates and select
                similar_words = list(set(similar_words))
                if len(similar_words) >= 2:
                    wrong_answers = random.sample(similar_words[:10], 2)
                else:
                    # Fallback options
                    fallbacks = ['important', 'different', 'various', 'specific', 'particular']
                    wrong_answers = [w for w in fallbacks if w != correct_answer.lower()][:2]
                
                # Ensure we have exactly 3 options including correct answer
                options = [correct_answer] + wrong_answers
                options = list(set(options))  # Remove duplicates
                
                # If we don't have enough options, add fallbacks
                while len(options) < 3:
                    new_option = self.model._get_weighted_random_word(set(options))
                    options.append(new_option)
                
                # Keep only 3 options
                options = options[:3]
                random.shuffle(options)
                
                questions.append({
                    "question": question_text,
                    "options": options,
                    "correct_answer": correct_answer
                })
        
        return questions if questions else [{
            "question": "Could not generate quality quiz questions.",
            "options": ["OK", "Try another document"],
            "correct_answer": "Try another document"
        }]

    def _clean_text(self, text):
        """Clean and normalize text"""
        if not text:
            return ""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s.,!?;:()\-]', '', text)
        return text.strip()

    def _split_into_sentences(self, text):
        """Split text into sentences"""
        if not text:
            return []
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _tokenize(self, text):
        """Tokenize text into words"""
        return re.findall(r'\b\w+\b', text.lower())

    def extract_text(self, file_path):
        """Extract text from various file formats"""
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
        """Extract text from TXT file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return self._clean_text(f.read())
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as f:
                return self._clean_text(f.read())

    def _extract_pdf(self, file_path):
        """Extract text from PDF file"""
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
        """Extract text from DOCX file"""
        try:
            doc = Document(file_path)
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            return self._clean_text(text)
        except Exception as e:
            raise ValueError(f"Error reading DOCX: {str(e)}")

# Global processor instance
processor = DocumentProcessor()

# -------------------------
# Routes (Combined)
# -------------------------

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

# OCR Routes
@app.route("/ocr1", methods=["GET","POST"])
def ocr_route():
    if request.method == "GET":
        return render_template("ocr1.html")
    
    file = request.files.get("file")
    if not file or file.filename == "":
        return render_template("ocr1.html", error="No file uploaded.")
    
    fname = secure_filename(file.filename)
    save_path = os.path.join(STATIC_UPLOAD_DIR, fname)
    file.save(save_path)
    image_url = url_for("static", filename=f"uploads/{fname}")
    
    try:
        raw_text = run_hybrid_ocr(save_path)
        normalized_text = normalize_tamil_text(raw_text)
        corrected_tamil, english_translation = call_gemini_with_prompt(normalized_text)
        
        # Append corrected tamil to corpus (so RNN can learn)
        try:
            with open(os.path.join(DATA_DIR, "corpus.txt"), "a", encoding="utf-8") as f:
                f.write("\n" + corrected_tamil)
        except Exception as e:
            print("Could not append to corpus:", e)
        
        # Also train processor on corrected Tamil (so incremental training happens)
        try:
            sequences_added = processor.process_document(corrected_tamil)
        except Exception as e:
            print("Processor training error:", e)
            sequences_added = 0
        
        # Also produce reconstructions for UI
        recon_examples = []
        try:
            # Use last up to 8 words as seed
            seed = ' '.join(corrected_tamil.split()[-8:]) if corrected_tamil else ''
            recon_examples = processor.reconstruct_text(seed, top_k=3) if seed else []
        except Exception as e:
            print("Reconstruction error:", e)
        
        return render_template("ocr1.html",
                               image_url=image_url,
                               extracted_text=raw_text,
                               corrected_tamil=corrected_tamil,
                               english_translation=english_translation,
                               sequences_added=sequences_added,
                               recon_examples=recon_examples)
    except Exception as e:
        return render_template("ocr1.html", error=f"OCR failed: {e}", trace=traceback.format_exc())

# LSTM Routes
@app.route("/rnn")
def rnn_dashboard():
    return render_template("rnn.html")

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file selected'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    if file:
        try:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            extracted_text = processor.extract_text(filepath)
            sequences_count = processor.process_document(extracted_text)
            
            # Append to global corpus file
            try:
                with open(os.path.join(DATA_DIR, "corpus.txt"), "a", encoding="utf-8") as f:
                    f.write("\n" + extracted_text)
            except Exception as e:
                print("Could not append document to corpus file:", e)
            
            os.remove(filepath)
            
            return jsonify({
                'success': True,
                'sequences': sequences_count,
                'preview': extracted_text[:400] + '...' if len(extracted_text) > 400 else extracted_text
            })
            
        except Exception as e:
            return jsonify({'error': f'Error processing file: {str(e)}'})
    
    return jsonify({'error': 'File upload failed'})

@app.route('/reconstruct', methods=['POST'])
def reconstruct_text():
    data = request.get_json()
    incomplete_text = data.get('text', '')
    
    try:
        predictions = processor.reconstruct_text(incomplete_text, top_k=3)
        return jsonify({
            'success': True,
            'predictions': predictions
        })
    except Exception as e:
        return jsonify({'error': f'Reconstruction failed: {str(e)}'})

@app.route('/summarize', methods=['POST'])
def summarize_document():
    try:
        summary = processor.summarize_document()
        return jsonify({
            'success': True,
            'summary': summary
        })
    except Exception as e:
        return jsonify({'error': f'Summarization failed: {str(e)}'})

@app.route('/generate_story', methods=['POST'])
def generate_story():
    try:
        story = processor.generate_story()
        return jsonify({
            'success': True,
            'story': story
        })
    except Exception as e:
        return jsonify({'error': f'Story generation failed: {str(e)}'})

@app.route('/analyze_style', methods=['POST'])
def analyze_style():
    try:
        analysis = processor.analyze_style()
        return jsonify({
            'success': True,
            'analysis': analysis
        })
    except Exception as e:
        return jsonify({'error': f'Style analysis failed: {str(e)}'})

@app.route('/generate_quiz', methods=['POST'])
def generate_quiz():
    try:
        quiz_data = processor.generate_quiz()
        # Store correct answers in session for verification
        session['quiz_answers'] = {q['question']: q['correct_answer'] for q in quiz_data}
        return jsonify({
            'success': True,
            'quiz': quiz_data
        })
    except Exception as e:
        return jsonify({'error': f'Quiz generation failed: {str(e)}'})

@app.route('/check_quiz', methods=['POST'])
def check_quiz():
    data = request.get_json()
    user_answers = data.get('answers', {})
    correct_answers = session.get('quiz_answers', {})
    
    score = 0
    total = len(correct_answers)
    results = {}
    
    for question, correct_answer in correct_answers.items():
        user_answer = user_answers.get(question, '')
        # Case-insensitive comparison and strip punctuation
        user_clean = user_answer.lower().strip('.,!?;')
        correct_clean = correct_answer.lower().strip('.,!?;')
        is_correct = user_clean == correct_clean
        
        if is_correct:
            score += 1
            
        results[question] = {
            'user_answer': user_answer,
            'correct_answer': correct_answer,
            'is_correct': is_correct
        }
    
    return jsonify({
        'success': True,
        'score': score,
        'total': total,
        'percentage': (score / total * 100) if total > 0 else 0,
        'results': results
    })

if __name__ == '__main__':
    print("Starting combined OCR + LSTM Flask application...")
    app.run(debug=True, host='0.0.0.0', port=5000)