# -*- coding: utf-8 -*-
"""EGLA_SCST_T5_Research_Pipeline.ipynb

Entity-Guided Lexical Anchoring + Self-Critical Sequence Training for T5 Question Generation
Paper-ready implementation – runs on Google Colab GPU.
"""

# ==================== CELL 1: Install Dependencies ====================
print("Installing required packages...")
!pip install -q transformers datasets torch torchtext nltk rouge-score sentencepiece protobuf accelerate evaluate gradio bert-score wandb

print("All packages installed successfully!")

# ==================== CELL 2: Import Libraries ====================
import torch
import torch.nn as nn
from transformers import T5Tokenizer, T5ForConditionalGeneration, get_linear_schedule_with_warmup
from torch.optim import AdamW
from datasets import load_dataset
import numpy as np
from tqdm.auto import tqdm
import nltk
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
from rouge_score import rouge_scorer
import random
import json
from torch.utils.data import Dataset, DataLoader
import warnings
import os
import gradio as gr
import pickle
import time
import matplotlib.pyplot as plt
import csv
from collections import Counter
from bert_score import BERTScorer

# Mount Google Drive for persistent storage
from google.colab import drive
drive.mount('/content/drive')

warnings.filterwarnings('ignore')
nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

print("All libraries imported successfully!")

# ==================== CELL 3: Configuration ====================
class Config:
    # Model
    MODEL_NAME = "google/flan-t5-small"   # Better than t5-small
    MAX_LENGTH = 384
    TARGET_MAX_LENGTH = 64

    # Training
    BATCH_SIZE = 4                        # Safe for Colab GPU (16GB)
    GRADIENT_ACCUMULATION_STEPS = 8       # Effective batch = 32
    EPOCHS = 3
    LEARNING_RATE = 3e-4
    WARMUP_STEPS = 500
    MAX_TRAIN_SAMPLES = 20000
    MAX_VAL_SAMPLES = 2000

    # Research Ablation Config
    ABLATION_TRAIN_SAMPLES = 5000
    ABLATION_VAL_SAMPLES = 500
    ABLATION_EPOCHS = 2

    # Reinforcement Learning (SCST)
    RL_EPOCHS = 1
    RL_LEARNING_RATE = 1e-5
    BLEU_WEIGHT = 0.5
    BERTSCORE_WEIGHT = 0.5

    # Generation
    NUM_BEAMS = 4
    MAX_GENERATION_LENGTH = 64
    REPETITION_PENALTY = 2.5

    # Q² Referee Model
    QA_REFEREE_MODEL = "distilbert-base-cased-distilled-squad"

    # Persistent paths on Google Drive
    DRIVE_BASE = "/content/drive/MyDrive/EGLA_SCST_T5"
    MODEL_SAVE_PATH = os.path.join(DRIVE_BASE, "model")
    ANALYTICAL_MODEL_PATH = os.path.join(DRIVE_BASE, "analytical_model")
    RESULTS_PATH = os.path.join(DRIVE_BASE, "results")

    @classmethod
    def ensure_dirs(cls):
        for p in [cls.MODEL_SAVE_PATH, cls.ANALYTICAL_MODEL_PATH, cls.RESULTS_PATH]:
            os.makedirs(p, exist_ok=True)
        print(f"✅ Directories ready at {cls.DRIVE_BASE}")

Config.ensure_dirs()

# ==================== CELL 4: Model Manager ====================
class ModelManager:
    def __init__(self):
        self.base_model_loaded = False
        self.analytical_model_loaded = False

    def save_training_history(self, history, filename="training_history.pkl"):
        with open(os.path.join(Config.RESULTS_PATH, filename), 'wb') as f:
            pickle.dump(history, f)

    def load_training_history(self, filename="training_history.pkl"):
        try:
            with open(os.path.join(Config.RESULTS_PATH, filename), 'rb') as f:
                return pickle.load(f)
        except:
            return None

    def model_exists(self, model_type="base"):
        path = Config.MODEL_SAVE_PATH if model_type == "base" else Config.ANALYTICAL_MODEL_PATH
        return os.path.exists(os.path.join(path, "pytorch_model.bin"))

    def save_model(self, model, tokenizer, model_type="base"):
        path = Config.MODEL_SAVE_PATH if model_type == "base" else Config.ANALYTICAL_MODEL_PATH
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
        print(f"✅ {model_type.capitalize()} model saved to {path}")

    def load_model(self, model_type="base"):
        path = Config.MODEL_SAVE_PATH if model_type == "base" else Config.ANALYTICAL_MODEL_PATH
        if self.model_exists(model_type):
            print(f"✅ Loading existing {model_type} model from {path}...")
            tokenizer = T5Tokenizer.from_pretrained(path)
            model = T5ForConditionalGeneration.from_pretrained(path)
            return model, tokenizer
        return None, None

model_manager = ModelManager()

# ==================== CELL 5: Dataset with EGLA ====================
class QuestionGenerationDataset(Dataset):
    def __init__(self, tokenizer, data, use_egla=True):
        self.tokenizer = tokenizer
        self.data = data
        self.use_egla = use_egla
        self.max_len = Config.MAX_LENGTH
        self.target_max_len = Config.TARGET_MAX_LENGTH

    def _extract_anchors(self, text):
        tokens = nltk.word_tokenize(text)
        pos_tags = nltk.pos_tag(tokens)
        anchors = [word for word, pos in pos_tags if pos in ['NNP', 'NN']]
        unique = []
        for a in anchors:
            if a not in unique and len(a) > 2:
                unique.append(a)
        return ", ".join(unique[:5])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        context = item['context']
        question = item['question']

        if self.use_egla:
            anchors = self._extract_anchors(context)
            input_text = f"question generation [ANCHORS: {anchors}]: {context}"
        else:
            input_text = f"generate question: {context}"

        inputs = self.tokenizer(input_text, max_length=self.max_len, padding='max_length', truncation=True, return_tensors="pt")
        targets = self.tokenizer(question, max_length=self.target_max_len, padding='max_length', truncation=True, return_tensors="pt")

        return {
            'input_ids': inputs['input_ids'].flatten(),
            'attention_mask': inputs['attention_mask'].flatten(),
            'labels': targets['input_ids'].flatten(),
            'raw_context': context,
            'raw_question': question
        }

def prepare_squad_data():
    cache_file = os.path.join(Config.DRIVE_BASE, "squad_data_cached.pkl")
    if os.path.exists(cache_file):
        print("Loading cached SQuAD data from Drive...")
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    print("Loading SQuAD dataset from Hugging Face...")
    dataset = load_dataset("squad")
    train_data = []
    valid_data = []

    for i, item in enumerate(tqdm(dataset['train'])):
        if i >= Config.MAX_TRAIN_SAMPLES: break
        train_data.append({'context': item['context'], 'question': item['question']})

    for i, item in enumerate(tqdm(dataset['validation'])):
        if i >= Config.MAX_VAL_SAMPLES: break
        valid_data.append({'context': item['context'], 'question': item['question']})

    with open(cache_file, 'wb') as f:
        pickle.dump((train_data, valid_data), f)

    print(f"Train: {len(train_data)}, Val: {len(valid_data)}")
    return train_data, valid_data

# ==================== CELL 6: EGLA_SCST_T5 Model Class ====================
class EGLA_SCST_T5:
    """EGLA-SCST-T5: Entity-Guided Lexical Anchoring + Self-Critical Sequence Training"""
    def __init__(self, model_name=Config.MODEL_NAME):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        existing_model, existing_tokenizer = model_manager.load_model("base")
        if existing_model is not None:
            self.model = existing_model
            self.tokenizer = existing_tokenizer
        else:
            self.tokenizer = T5Tokenizer.from_pretrained(model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(model_name)

        self.model.to(self.device)

    def save(self):
        model_manager.save_model(self.model, self.tokenizer, "base")

    def train_sft(self, train_loader, val_loader, epochs=Config.EPOCHS):
        optimizer = AdamW(self.model.parameters(), lr=Config.LEARNING_RATE)
        total_steps = len(train_loader) * epochs // Config.GRADIENT_ACCUMULATION_STEPS
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=Config.WARMUP_STEPS, num_training_steps=total_steps)

        best_bleu = 0.0
        training_losses, val_bleu_scores, val_rouge_scores = [], [], []

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            optimizer.zero_grad()
            progress = tqdm(train_loader, desc=f"SFT Epoch {epoch+1}/{epochs}")

            for step, batch in enumerate(progress):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / Config.GRADIENT_ACCUMULATION_STEPS
                loss.backward()

                if (step + 1) % Config.GRADIENT_ACCUMULATION_STEPS == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                total_loss += loss.item() * Config.GRADIENT_ACCUMULATION_STEPS
                progress.set_postfix({'loss': f'{loss.item():.4f}'})

            avg_loss = total_loss / len(train_loader)
            training_losses.append(avg_loss)

            val_bleu, val_rouge = self.evaluate(val_loader)
            val_bleu_scores.append(val_bleu)
            val_rouge_scores.append(val_rouge)

            print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Val BLEU={val_bleu:.4f}, Val ROUGE-L={val_rouge:.4f}")

            if val_bleu > best_bleu:
                best_bleu = val_bleu
                self.save()
                print(f"✅ Best model saved (BLEU={best_bleu:.4f})")

        history = {'training_losses': training_losses, 'val_bleu_scores': val_bleu_scores, 'val_rouge_scores': val_rouge_scores}
        model_manager.save_training_history(history)
        return training_losses, val_bleu_scores, val_rouge_scores

    def evaluate(self, loader):
        self.model.eval()
        predictions, references = [], []
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

        with torch.no_grad():
            for batch in tqdm(loader, desc="Evaluating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                generated = self.model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                                max_length=Config.MAX_GENERATION_LENGTH,
                                                num_beams=Config.NUM_BEAMS,
                                                repetition_penalty=Config.REPETITION_PENALTY,
                                                early_stopping=True)
                preds = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
                refs = self.tokenizer.batch_decode(batch['labels'], skip_special_tokens=True)
                predictions.extend(preds)
                references.extend(refs)

        smoothie = SmoothingFunction().method4
        bleu = corpus_bleu([[r] for r in references], predictions, smoothing_function=smoothie)
        rouge_scores = [scorer.score(ref, pred)['rougeL'].fmeasure for pred, ref in zip(predictions, references)]
        rouge = np.mean(rouge_scores)
        return bleu, rouge

    def generate_question(self, context):
        self.model.eval()
        tokens = nltk.word_tokenize(context)
        pos_tags = nltk.pos_tag(tokens)
        anchors = [w for w, p in pos_tags if p in ['NNP', 'NN']]
        unique = []
        for a in anchors:
            if a not in unique and len(a) > 2:
                unique.append(a)
        anchor_str = ", ".join(unique[:5])
        input_text = f"question generation [ANCHORS: {anchor_str}]: {context}"
        inputs = self.tokenizer(input_text, return_tensors="pt", max_length=Config.MAX_LENGTH, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            generated = self.model.generate(**inputs, max_length=Config.MAX_GENERATION_LENGTH,
                                           num_beams=Config.NUM_BEAMS, repetition_penalty=Config.REPETITION_PENALTY,
                                           early_stopping=True)
        return self.tokenizer.decode(generated[0], skip_special_tokens=True)

# ==================== CELL 7: SCST Trainer (Optimised) ====================
class SCSTTrainer:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        # Added idf=False for speed and memory efficiency on Colab
        self.bert_scorer = BERTScorer(lang="en", rescale_with_baseline=True, idf=False, device=device)
        self.smoothie = SmoothingFunction().method4

    def _reward(self, predictions, references):
        _, _, F1 = self.bert_scorer.score(predictions, references)
        bert_scores = F1.tolist()
        rewards = []
        for i, pred in enumerate(predictions):
            ref_tokens = [word_tokenize(references[i].lower())]
            pred_tokens = word_tokenize(pred.lower())
            bleu = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=self.smoothie)
            reward = Config.BLEU_WEIGHT * bleu + Config.BERTSCORE_WEIGHT * bert_scores[i]
            rewards.append(reward)
        return torch.tensor(rewards, device=self.device)

    def train_step(self, batch, optimizer, scheduler):
        self.model.train()
        input_ids = batch['input_ids'].to(self.device)
        attention_mask = batch['attention_mask'].to(self.device)
        references = batch['raw_question']

        # Sampled (policy) output
        sampled_outputs = self.model.generate(
            input_ids=input_ids, attention_mask=attention_mask,
            max_length=Config.MAX_GENERATION_LENGTH, do_sample=True, top_p=0.9,
            return_dict_in_generate=True, output_scores=True
        )
        sampled_ids = sampled_outputs.sequences

        # Greedy (baseline) output
        with torch.no_grad():
            greedy_ids = self.model.generate(
                input_ids=input_ids, attention_mask=attention_mask,
                max_length=Config.MAX_GENERATION_LENGTH, do_sample=False,
                return_dict_in_generate=True
            ).sequences

        sampled_texts = self.tokenizer.batch_decode(sampled_ids, skip_special_tokens=True)
        greedy_texts = self.tokenizer.batch_decode(greedy_ids, skip_special_tokens=True)

        reward_sampled = self._reward(sampled_texts, references)
        reward_greedy = self._reward(greedy_texts, references)
        advantage = reward_sampled - reward_greedy.detach()

        # Compute log probability of sampled sequence
        decoder_input_ids = sampled_ids[:, :-1]
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids)
        logits = outputs.logits
        log_probs = torch.log_softmax(logits, dim=-1)
        target_ids = sampled_ids[:, 1:]
        per_token_log_prob = torch.gather(log_probs, 2, target_ids.unsqueeze(-1)).squeeze(-1)
        mask = (target_ids != self.tokenizer.pad_token_id).float()
        seq_log_prob = (per_token_log_prob * mask).sum(dim=1)

        rl_loss = -(advantage * seq_log_prob).mean()

        optimizer.zero_grad()
        rl_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        return rl_loss.item(), advantage.mean().item()

# ==================== CELL 8: Full Training Pipeline ====================
def train_full_model():
    print("=== Starting Full Training (SFT + RL) for EGLA-SCST-T5 ===")
    train_data, val_data = prepare_squad_data()

    model = EGLA_SCST_T5(Config.MODEL_NAME)
    train_dataset = QuestionGenerationDataset(model.tokenizer, train_data, use_egla=True)
    val_dataset = QuestionGenerationDataset(model.tokenizer, val_data, use_egla=True)
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

    # Stage 1: Supervised Fine-Tuning
    print("\n🚀 Stage 1: Supervised Fine-Tuning (SFT)")
    model.train_sft(train_loader, val_loader, epochs=Config.EPOCHS)

    # Stage 2: Reinforcement Learning (SCST)
    print("\n🌟 Stage 2: Self-Critical Sequence Training (SCST)")
    rl_trainer = SCSTTrainer(model.model, model.tokenizer, model.device)
    rl_optimizer = AdamW(model.model.parameters(), lr=Config.RL_LEARNING_RATE)
    rl_scheduler = get_linear_schedule_with_warmup(rl_optimizer, num_warmup_steps=0,
                                                   num_training_steps=len(train_loader)*Config.RL_EPOCHS)

    best_bleu = 0.0
    for epoch in range(Config.RL_EPOCHS):
        total_loss, total_adv = 0, 0
        progress = tqdm(train_loader, desc=f"RL Epoch {epoch+1}/{Config.RL_EPOCHS}")
        for batch in progress:
            loss, adv = rl_trainer.train_step(batch, rl_optimizer, rl_scheduler)
            total_loss += loss
            total_adv += adv
            progress.set_postfix({'loss': f'{loss:.4f}', 'adv': f'{adv:.4f}'})

        val_bleu, val_rouge = model.evaluate(val_loader)
        print(f"RL Epoch {epoch+1}: Avg Loss={total_loss/len(train_loader):.4f}, Val BLEU={val_bleu:.4f}")
        if val_bleu > best_bleu:
            best_bleu = val_bleu
            model.save()
            print(f"✅ Best RL model saved (BLEU={best_bleu:.4f})")

    print("\n✅ Training completed.")
    return model

# ==================== CELL 9: Evaluation & Metrics ====================
class ComprehensiveEvaluator:
    def __init__(self, model):
        self.model = model
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

    def evaluate_model(self, test_data, num_samples=500):
        print("Running comprehensive evaluation...")
        predictions, references = [], []
        self.model.model.eval()

        for i, item in enumerate(tqdm(test_data[:num_samples])):
            context = item['context']
            ref = item['question']
            pred = self.model.generate_question(context)
            predictions.append(pred)
            references.append([ref])

        metrics = self.calculate_all_metrics(predictions, references)
        return metrics, predictions, references

    def calculate_all_metrics(self, predictions, references):
        flat_refs = [r[0] for r in references]
        bleu_1 = corpus_bleu(references, predictions, weights=(1,0,0,0))
        bleu_2 = corpus_bleu(references, predictions, weights=(0.5,0.5,0,0))
        bleu_3 = corpus_bleu(references, predictions, weights=(0.33,0.33,0.33,0))
        bleu_4 = corpus_bleu(references, predictions, weights=(0.25,0.25,0.25,0.25))

        rouge_scores = self.calculate_rouge(predictions, flat_refs)
        exact_match = sum(p.lower() == r.lower() for p, r in zip(predictions, flat_refs)) / len(predictions)
        f1_score = self.calculate_f1(predictions, flat_refs)
        quality = self.calculate_quality_metrics(predictions)

        return {
            'bleu_1': bleu_1, 'bleu_2': bleu_2, 'bleu_3': bleu_3, 'bleu_4': bleu_4,
            'rouge1': rouge_scores['rouge1'], 'rouge2': rouge_scores['rouge2'], 'rougeL': rouge_scores['rougeL'],
            'exact_match': exact_match, 'f1_score': f1_score,
            **quality
        }

    def calculate_rouge(self, predictions, references):
        r1, r2, rl = [], [], []
        for p, r in zip(predictions, references):
            scores = self.rouge_scorer.score(r, p)
            r1.append(scores['rouge1'].fmeasure)
            r2.append(scores['rouge2'].fmeasure)
            rl.append(scores['rougeL'].fmeasure)
        return {'rouge1': np.mean(r1), 'rouge2': np.mean(r2), 'rougeL': np.mean(rl)}

    def calculate_f1(self, predictions, references):
        f1s = []
        for p, r in zip(predictions, references):
            p_set = set(p.lower().split())
            r_set = set(r.lower().split())
            if not p_set or not r_set:
                f1s.append(0.0)
                continue
            common = len(p_set & r_set)
            prec = common / len(p_set)
            rec = common / len(r_set)
            f1s.append(2 * prec * rec / (prec + rec) if (prec+rec)>0 else 0.0)
        return np.mean(f1s)

    def calculate_quality_metrics(self, predictions):
        total = len(predictions)
        has_q = sum(1 for q in predictions if q.strip().endswith('?')) / total
        avg_len = np.mean([len(q.split()) for q in predictions])
        good_len = sum(1 for q in predictions if 4 <= len(q.split()) <= 20) / total
        return {'question_mark_rate': has_q, 'avg_question_length': avg_len, 'good_length_rate': good_len}

    def calculate_q2_score(self, predictions, contexts, correct_answers):
        print("Calculating Q² (Question-Answer Consistency) Score...")
        from transformers import pipeline
        device = 0 if torch.cuda.is_available() else -1
        qa = pipeline("question-answering", model=Config.QA_REFEREE_MODEL, device=device)
        scores = []
        for pred, ctx, ans in zip(predictions, contexts, correct_answers):
            try:
                result = qa(question=pred, context=ctx)
                pred_tokens = result['answer'].lower().split()
                ref_tokens = ans.lower().split()
                common = Counter(pred_tokens) & Counter(ref_tokens)
                num_same = sum(common.values())
                if num_same == 0:
                    scores.append(0.0)
                else:
                    prec = num_same / len(pred_tokens)
                    rec = num_same / len(ref_tokens)
                    f1 = 2 * prec * rec / (prec + rec) if (prec+rec)>0 else 0.0
                    scores.append(f1)
            except:
                scores.append(0.0)
        return np.mean(scores)

    def export_results_for_paper(self, predictions, references, contexts, filename="human_eval_sample.csv"):
        path = os.path.join(Config.RESULTS_PATH, filename)
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Context', 'Reference Question', 'Generated Question', 'Human Score (1-5)', 'Notes'])
            indices = random.sample(range(len(predictions)), min(50, len(predictions)))
            for idx in indices:
                writer.writerow([contexts[idx], references[idx][0], predictions[idx], '', ''])
        print(f"✅ Exported to {path}")

# ==================== CELL 10: Ablation Study ====================
class ResearchAblationSuite:
    def __init__(self):
        self.results = {}

    def run_study(self, train_data, val_data, test_contexts, test_answers):
        configs = [
            {"name": "Baseline (Vanilla T5)", "egla": False, "rl": False},
            {"name": "T5 + EGLA (Anchoring)", "egla": True, "rl": False},
            {"name": "T5 + SCST (RL Optimization)", "egla": False, "rl": True},
            {"name": "EGLA-SCST-T5 (Proposed)", "egla": True, "rl": True}
        ]

        print("\n🔬 STARTING RESEARCH ABLATION STUDY...")
        for cfg in configs:
            print(f"\n▶️ Running: {cfg['name']}")
            model = EGLA_SCST_T5(Config.MODEL_NAME)

            train_ds = QuestionGenerationDataset(model.tokenizer, train_data[:Config.ABLATION_TRAIN_SAMPLES], use_egla=cfg['egla'])
            val_ds = QuestionGenerationDataset(model.tokenizer, val_data[:Config.ABLATION_VAL_SAMPLES], use_egla=cfg['egla'])
            train_loader = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=Config.BATCH_SIZE, shuffle=False)

            # SFT
            model.train_sft(train_loader, val_loader, epochs=Config.ABLATION_EPOCHS)

            # RL (if applicable)
            if cfg['rl']:
                print("  - Applying SCST...")
                rl_trainer = SCSTTrainer(model.model, model.tokenizer, model.device)
                rl_optim = AdamW(model.model.parameters(), lr=Config.RL_LEARNING_RATE)
                rl_sched = get_linear_schedule_with_warmup(rl_optim, 0, len(train_loader))
                for _ in range(1):  # one RL epoch for ablation
                    for batch in train_loader:
                        rl_trainer.train_step(batch, rl_optim, rl_sched)

            # Evaluate on test subset
            evaluator = ComprehensiveEvaluator(model)
            test_subset = [{'context': c, 'question': ''} for c in test_contexts[:100]]
            metrics, preds, _ = evaluator.evaluate_model(test_subset, num_samples=100)
            q2 = evaluator.calculate_q2_score(preds, test_contexts[:100], test_answers[:100])

            self.results[cfg['name']] = {
                'BLEU-4': metrics['bleu_4'],
                'ROUGE-L': metrics['rougeL'],
                'Q² Score': q2
            }
            del model
            torch.cuda.empty_cache()

        self.generate_report()

    def generate_report(self):
        print("\n" + "="*70)
        print("📑 RESEARCH PAPER RESULTS TABLE (EGLA-SCST-T5)")
        print("="*70)
        print(f"{'Method':<30} {'BLEU-4':<10} {'ROUGE-L':<10} {'Q² Score':<10}")
        print("-"*70)
        for name, scores in self.results.items():
            print(f"{name:<30} {scores['BLEU-4']:<10.4f} {scores['ROUGE-L']:<10.4f} {scores['Q² Score']:<10.4f}")
        print("="*70)
        with open(os.path.join(Config.RESULTS_PATH, 'ablation_results.json'), 'w') as f:
            json.dump(self.results, f)

# ==================== CELL 11: Main Execution ====================
if __name__ == "__main__":
    # 1. Train or load existing EGLA-SCST-T5 model
    if model_manager.model_exists("base"):
        print("✅ Existing EGLA-SCST-T5 model found. Loading...")
        trained_model = EGLA_SCST_T5(Config.MODEL_NAME)
    else:
        print("No existing model. Starting full training...")
        trained_model = train_full_model()

    # 2. Prepare test data for evaluation
    dataset = load_dataset("squad")
    test_data = []
    test_contexts = []
    test_answers = []
    for i, item in enumerate(dataset['validation']):
        if i >= 500: break
        test_data.append({'context': item['context'], 'question': item['question']})
        test_contexts.append(item['context'])
        test_answers.append(item['answers']['text'][0] if item['answers']['text'] else "")

    # 3. Comprehensive evaluation
    evaluator = ComprehensiveEvaluator(trained_model)
    metrics, predictions, references = evaluator.evaluate_model(test_data, num_samples=500)
    q2 = evaluator.calculate_q2_score(predictions, test_contexts, test_answers)
    metrics['q2_score'] = q2
    evaluator.export_results_for_paper(predictions, references, test_contexts)

    # Print final metrics
    print("\n" + "="*80)
    print("📊 EGLA-SCST-T5 FINAL TEST SET RESULTS")
    print("="*80)
    print(f"BLEU-4: {metrics['bleu_4']:.4f}")
    print(f"ROUGE-L: {metrics['rougeL']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print(f"Q² Consistency: {metrics['q2_score']:.4f}")
    print(f"Question Mark Rate: {metrics['question_mark_rate']*100:.2f}%")
    print(f"Avg Question Length: {metrics['avg_question_length']:.2f}")
    print("="*80)

    # 4. (Optional) Run Ablation Study – uncomment if you have time
    # train_data, val_data = prepare_squad_data()
    # suite = ResearchAblationSuite()
    # suite.run_study(train_data, val_data, test_contexts, test_answers)

    print("\n✅ All done. Model and results saved to Google Drive at:")
    print(f"   {Config.DRIVE_BASE}")