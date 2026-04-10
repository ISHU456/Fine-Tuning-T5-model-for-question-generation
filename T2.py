# -*- coding: utf-8 -*-
"""Hybrid_Knowledge_Fine_Tuned_T5_Model_Question_Generation_Fixed.ipynb

Research-grade implementation with EGLA, SCST RL, and Q² evaluation.
All bugs fixed, ready for publication.
"""

# ==================== CELL 1: Install & Import ====================
print("Installing required packages...")
!pip install -q transformers datasets torch torchtext nltk rouge-score sentencepiece protobuf accelerate evaluate gradio bert-score wandb

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import (
    T5Tokenizer, T5ForConditionalGeneration,
    get_linear_schedule_with_warmup
)
from datasets import load_dataset
import numpy as np
import random
import pickle
import os
import time
import json
import csv
from tqdm.auto import tqdm
import nltk
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
from rouge_score import rouge_scorer
from bert_score import BERTScorer
import warnings
warnings.filterwarnings('ignore')

nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

# Optional: Weights & Biases
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

print("All imports successful!")

# ==================== CELL 2: Configuration ====================
class Config:
    # Model
    MODEL_NAME = "t5-small"          # Use "google/flan-t5-small" for better performance
    MAX_LENGTH = 384
    TARGET_MAX_LENGTH = 64

    # Training (SFT)
    BATCH_SIZE = 4                    # Reduced for RL memory
    GRADIENT_ACCUMULATION_STEPS = 8   # Effective batch = 32
    SFT_EPOCHS = 3
    LEARNING_RATE = 3e-4
    WARMUP_STEPS = 500

    # Reinforcement Learning (SCST)
    RL_EPOCHS = 1                     # Usually 1-2 suffices after SFT
    RL_LEARNING_RATE = 1e-5
    BLEU_WEIGHT = 0.5
    BERTSCORE_WEIGHT = 0.5

    # Generation
    NUM_BEAMS = 4
    MAX_GENERATION_LENGTH = 64
    REPETITION_PENALTY = 2.5

    # Data limits (adjust for speed vs quality)
    MAX_TRAIN_SAMPLES = 20000         # Use full 87k for final paper
    MAX_VAL_SAMPLES = 2000
    MAX_TEST_SAMPLES = 1000           # Separate test set

    # Q² referee model
    QA_REFEREE_MODEL = "distilbert-base-cased-distilled-squad"

    # Paths (Google Drive for persistence)
    DRIVE_MOUNT = "/content/drive"
    DRIVE_PATH = os.path.join(DRIVE_MOUNT, "MyDrive/QuestionGeneration")
    MODEL_SAVE_PATH = os.path.join(DRIVE_PATH, "t5_qg_model")
    RESULTS_PATH = os.path.join(DRIVE_PATH, "results")

    # Create directories
    @classmethod
    def ensure_dirs(cls):
        os.makedirs(cls.MODEL_SAVE_PATH, exist_ok=True)
        os.makedirs(cls.RESULTS_PATH, exist_ok=True)
        print(f"✅ Directories ready: {cls.MODEL_SAVE_PATH}")

Config.ensure_dirs()

# ==================== CELL 3: Dataset with EGLA ====================
class QGDataset(Dataset):
    def __init__(self, tokenizer, data, use_egla=True):
        self.tokenizer = tokenizer
        self.data = data
        self.use_egla = use_egla
        self.max_len = Config.MAX_LENGTH
        self.target_max_len = Config.TARGET_MAX_LENGTH

    def _extract_anchors(self, text):
        """Entity-Guided Lexical Anchoring (EGLA)"""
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

        # Tokenize input
        inputs = self.tokenizer(
            input_text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )
        # Tokenize target
        targets = self.tokenizer(
            question,
            max_length=self.target_max_len,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )
        return {
            'input_ids': inputs['input_ids'].squeeze(0),
            'attention_mask': inputs['attention_mask'].squeeze(0),
            'labels': targets['input_ids'].squeeze(0),
            'raw_context': context,
            'raw_question': question
        }

# ==================== CELL 4: Data Loading with Cache & Test Split ====================
def load_squad_split():
    """Load train/val/test splits. Test is held-out from validation."""
    cache_file = "/content/squad_splits.pkl"
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    print("Loading SQuAD dataset...")
    dataset = load_dataset("squad")
    train_full = list(dataset['train'])
    val_full = list(dataset['validation'])

    # Shuffle validation and split into val and test
    random.seed(42)
    random.shuffle(val_full)
    val_size = Config.MAX_VAL_SAMPLES
    test_size = min(Config.MAX_TEST_SAMPLES, len(val_full) - val_size)
    val_data = val_full[:val_size]
    test_data = val_full[val_size:val_size+test_size]

    # Limit training samples
    train_data = train_full[:Config.MAX_TRAIN_SAMPLES]

    # Convert to dict format
    train = [{'context': item['context'], 'question': item['question']} for item in train_data]
    val = [{'context': item['context'], 'question': item['question']} for item in val_data]
    test = [{'context': item['context'], 'question': item['question'], 'answers': item['answers']['text'][0] if item['answers']['text'] else ''} for item in test_data]

    result = (train, val, test)
    with open(cache_file, 'wb') as f:
        pickle.dump(result, f)
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    return train, val, test

# ==================== CELL 5: T5 Model with EGLA Generation ====================
class T5QGModel:
    def __init__(self, model_name=Config.MODEL_NAME, load_from_checkpoint=True):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)

        if load_from_checkpoint and os.path.exists(os.path.join(Config.MODEL_SAVE_PATH, "pytorch_model.bin")):
            print("Loading fine-tuned model from checkpoint...")
            self.model = T5ForConditionalGeneration.from_pretrained(Config.MODEL_SAVE_PATH)
            self.tokenizer = T5Tokenizer.from_pretrained(Config.MODEL_SAVE_PATH)
        else:
            print(f"Initializing new {model_name}...")
            self.model = T5ForConditionalGeneration.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.train()

    def save(self):
        self.model.save_pretrained(Config.MODEL_SAVE_PATH)
        self.tokenizer.save_pretrained(Config.MODEL_SAVE_PATH)
        print(f"Model saved to {Config.MODEL_SAVE_PATH}")

    def generate_question(self, context, use_egla=True):
        self.model.eval()
        if use_egla:
            # Extract anchors (same as training)
            tokens = nltk.word_tokenize(context)
            pos_tags = nltk.pos_tag(tokens)
            anchors = [w for w, p in pos_tags if p in ['NNP', 'NN']]
            unique = []
            for a in anchors:
                if a not in unique and len(a) > 2:
                    unique.append(a)
            anchor_str = ", ".join(unique[:5])
            input_text = f"question generation [ANCHORS: {anchor_str}]: {context}"
        else:
            input_text = f"generate question: {context}"

        inputs = self.tokenizer(input_text, return_tensors="pt", max_length=Config.MAX_LENGTH, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_length=Config.MAX_GENERATION_LENGTH,
                num_beams=Config.NUM_BEAMS,
                repetition_penalty=Config.REPETITION_PENALTY,
                early_stopping=True
            )
        question = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        return question

# ==================== CELL 6: SCST Trainer (Fixed RL Loss) ====================
class SCSTTrainer:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = model.device
        self.bert_scorer = BERTScorer(lang="en", rescale_with_baseline=True, device=self.device)
        self.smoothie = SmoothingFunction().method4

    def _reward(self, predictions, references):
        """Combined BLEU + BERTScore reward"""
        # BERTScore
        P, R, F1 = self.bert_scorer.score(predictions, references)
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
        attn_mask = batch['attention_mask'].to(self.device)
        references = batch['raw_question']

        # 1. Sampled (policy) output
        sampled_outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_length=Config.MAX_GENERATION_LENGTH,
            do_sample=True,
            top_p=0.9,
            return_dict_in_generate=True,
            output_scores=True
        )
        sampled_ids = sampled_outputs.sequences

        # 2. Greedy (baseline) output
        with torch.no_grad():
            greedy_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_length=Config.MAX_GENERATION_LENGTH,
                do_sample=False,
                return_dict_in_generate=True
            ).sequences

        # Decode for reward
        sampled_texts = self.tokenizer.batch_decode(sampled_ids, skip_special_tokens=True)
        greedy_texts = self.tokenizer.batch_decode(greedy_ids, skip_special_tokens=True)

        reward_sampled = self._reward(sampled_texts, references)
        reward_greedy = self._reward(greedy_texts, references)
        advantage = reward_sampled - reward_greedy.detach()  # Detach baseline

        # 3. Compute log probability of sampled sequence (no labels!)
        # Forward pass to get logits
        outputs = self.model(input_ids=input_ids, attention_mask=attn_mask)
        logits = outputs.logits  # [batch, seq_len, vocab]
        # Align with sampled_ids (which include start token)
        # We need logits for each position (shifted)
        log_probs = torch.log_softmax(logits, dim=-1)
        # sampled_ids shape: [batch, gen_len]; we need log_probs for each token
        # The generated sequence includes the start token, but logits are for predicting next token
        # Standard SCST: use logits at each step to get prob of the token that was sampled.
        # Simpler: reuse the scores from generate (output_scores) but they are per-step.
        # We'll recompute properly:
        # Create decoder input ids from sampled_ids (shifted right)
        decoder_input_ids = sampled_ids[:, :-1]  # remove last token (EOS)
        # Forward with decoder_input_ids
        outputs2 = self.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            decoder_input_ids=decoder_input_ids
        )
        logits2 = outputs2.logits  # [batch, gen_len-1, vocab]
        log_probs2 = torch.log_softmax(logits2, dim=-1)
        # Target tokens are sampled_ids[:, 1:] (skip start token)
        target_ids = sampled_ids[:, 1:]
        # Gather log probs
        per_token_log_prob = torch.gather(log_probs2, 2, target_ids.unsqueeze(-1)).squeeze(-1)
        mask = (target_ids != self.tokenizer.pad_token_id).float()
        seq_log_prob = (per_token_log_prob * mask).sum(dim=1)

        # 4. RL loss = - advantage * log_prob
        rl_loss = -(advantage * seq_log_prob).mean()

        optimizer.zero_grad()
        rl_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        return rl_loss.item(), advantage.mean().item()

# ==================== CELL 7: Evaluation Metrics ====================
def compute_metrics(predictions, references):
    """BLEU-4, ROUGE-L, Exact Match, F1, BERTScore"""
    smoothie = SmoothingFunction().method4
    bleu = corpus_bleu([[r] for r in references], predictions, smoothing_function=smoothie)

    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge_scores = [scorer.score(ref, pred)['rougeL'].fmeasure for pred, ref in zip(predictions, references)]
    rouge = np.mean(rouge_scores)

    # Exact Match
    em = sum(1 for p, r in zip(predictions, references) if p.strip().lower() == r.strip().lower()) / len(predictions)

    # F1 (token overlap)
    f1_list = []
    for p, r in zip(predictions, references):
        p_tokens = set(p.lower().split())
        r_tokens = set(r.lower().split())
        if not p_tokens or not r_tokens:
            f1_list.append(0.0)
            continue
        common = len(p_tokens & r_tokens)
        prec = common / len(p_tokens)
        rec = common / len(r_tokens)
        if prec + rec > 0:
            f1_list.append(2 * prec * rec / (prec + rec))
        else:
            f1_list.append(0.0)
    f1 = np.mean(f1_list)

    # BERTScore
    P, R, F1_bert = BERTScorer(lang="en", rescale_with_baseline=True).score(predictions, references)
    bert_f1 = F1_bert.mean().item()

    return {'bleu': bleu, 'rougeL': rouge, 'exact_match': em, 'f1': f1, 'bertscore_f1': bert_f1}

def q2_score(model, contexts, ground_truth_answers, referee_model_name=Config.QA_REFEREE_MODEL):
    """Q² Consistency: Referee QA model answers generated questions; compute exact match with ground truth."""
    from transformers import pipeline
    device = 0 if torch.cuda.is_available() else -1
    qa_pipeline = pipeline("question-answering", model=referee_model_name, device=device)

    scores = []
    for ctx, true_ans in zip(contexts, ground_truth_answers):
        # Generate question using our model
        question = model.generate_question(ctx, use_egla=True)
        try:
            pred = qa_pipeline(question=question, context=ctx)
            pred_ans = pred['answer'].strip().lower()
            true_ans_lower = true_ans.strip().lower()
            # Exact match as measure
            match = 1.0 if pred_ans == true_ans_lower else 0.0
            scores.append(match)
        except:
            scores.append(0.0)
    return np.mean(scores)

# ==================== CELL 8: Training Functions ====================
def train_sft(model, train_loader, val_loader, epochs=Config.SFT_EPOCHS):
    optimizer = AdamW(model.model.parameters(), lr=Config.LEARNING_RATE)
    total_steps = len(train_loader) * epochs // Config.GRADIENT_ACCUMULATION_STEPS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=Config.WARMUP_STEPS, num_training_steps=total_steps)

    best_bleu = 0.0
    history = {'train_loss': [], 'val_bleu': []}

    for epoch in range(epochs):
        model.model.train()
        total_loss = 0
        optimizer.zero_grad()
        progress = tqdm(train_loader, desc=f"SFT Epoch {epoch+1}/{epochs}")
        for step, batch in enumerate(progress):
            input_ids = batch['input_ids'].to(model.device)
            attn_mask = batch['attention_mask'].to(model.device)
            labels = batch['labels'].to(model.device)

            outputs = model.model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            loss = outputs.loss / Config.GRADIENT_ACCUMULATION_STEPS
            loss.backward()

            if (step + 1) % Config.GRADIENT_ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += loss.item() * Config.GRADIENT_ACCUMULATION_STEPS
            progress.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(train_loader)
        # Validation
        val_metrics = evaluate_model(model, val_loader)
        bleu = val_metrics['bleu']
        history['train_loss'].append(avg_loss)
        history['val_bleu'].append(bleu)
        print(f"Epoch {epoch+1}: Train Loss {avg_loss:.4f}, Val BLEU {bleu:.4f}")

        if bleu > best_bleu:
            best_bleu = bleu
            model.save()
            print(f"✅ Saved best model (BLEU={bleu:.4f})")

    return history

def train_rl(model, train_loader, val_loader, rl_epochs=Config.RL_EPOCHS):
    rl_trainer = SCSTTrainer(model.model, model.tokenizer)
    optimizer = AdamW(model.model.parameters(), lr=Config.RL_LEARNING_RATE)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=len(train_loader)*rl_epochs)

    best_bleu = 0.0
    for epoch in range(rl_epochs):
        model.model.train()
        total_rl_loss = 0
        total_adv = 0
        progress = tqdm(train_loader, desc=f"RL Epoch {epoch+1}/{rl_epochs}")
        for batch in progress:
            loss, adv = rl_trainer.train_step(batch, optimizer, scheduler)
            total_rl_loss += loss
            total_adv += adv
            progress.set_postfix({'loss': f'{loss:.4f}', 'adv': f'{adv:.4f}'})

        avg_loss = total_rl_loss / len(train_loader)
        val_metrics = evaluate_model(model, val_loader)
        bleu = val_metrics['bleu']
        print(f"RL Epoch {epoch+1}: Loss {avg_loss:.4f}, Val BLEU {bleu:.4f}")
        if bleu > best_bleu:
            best_bleu = bleu
            model.save()
            print(f"✅ Saved best RL model (BLEU={bleu:.4f})")

def evaluate_model(model, dataloader):
    model.model.eval()
    predictions = []
    references = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(model.device)
            attn_mask = batch['attention_mask'].to(model.device)
            generated = model.model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_length=Config.MAX_GENERATION_LENGTH,
                num_beams=Config.NUM_BEAMS,
                repetition_penalty=Config.REPETITION_PENALTY,
                early_stopping=True
            )
            pred_texts = model.tokenizer.batch_decode(generated, skip_special_tokens=True)
            ref_texts = model.tokenizer.batch_decode(batch['labels'], skip_special_tokens=True)
            predictions.extend(pred_texts)
            references.extend(ref_texts)
    metrics = compute_metrics(predictions, references)
    return metrics

# ==================== CELL 9: Ablation Study (Fixed) ====================
def run_ablation(train_data, val_data, test_data, test_contexts, test_answers):
    configs = [
        {"name": "Baseline (No EGLA, No RL)", "egla": False, "rl": False},
        {"name": "EGLA Only", "egla": True, "rl": False},
        {"name": "SCST Only", "egla": False, "rl": True},
        {"name": "Proposed (EGLA+SCST)", "egla": True, "rl": True}
    ]
    results = {}
    for cfg in configs:
        print(f"\n🔬 Running: {cfg['name']}")
        # Create fresh model
        model = T5QGModel(load_from_checkpoint=False)
        # Prepare dataloaders with EGLA flag
        train_dataset = QGDataset(model.tokenizer, train_data[:5000], use_egla=cfg['egla'])  # smaller for speed
        val_dataset = QGDataset(model.tokenizer, val_data[:1000], use_egla=cfg['egla'])
        train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

        # SFT for 2 epochs (consistent across all)
        train_sft(model, train_loader, val_loader, epochs=2)
        if cfg['rl']:
            train_rl(model, train_loader, val_loader, rl_epochs=1)

        # Evaluate on test set
        test_dataset = QGDataset(model.tokenizer, test_data, use_egla=cfg['egla'])
        test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
        metrics = evaluate_model(model, test_loader)
        # Q² on test set (small subset for speed)
        q2 = q2_score(model, test_contexts[:100], test_answers[:100])
        results[cfg['name']] = {
            'BLEU-4': metrics['bleu'],
            'ROUGE-L': metrics['rougeL'],
            'Q² Score': q2
        }
        # Clean up to free memory
        del model
        torch.cuda.empty_cache()

    # Save results
    with open(os.path.join(Config.RESULTS_PATH, 'ablation_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print("\n📊 Ablation Results Table:")
    print(f"{'Method':<30} {'BLEU-4':<10} {'ROUGE-L':<10} {'Q² Score':<10}")
    for name, scores in results.items():
        print(f"{name:<30} {scores['BLEU-4']:<10.4f} {scores['ROUGE-L']:<10.4f} {scores['Q² Score']:<10.4f}")
    return results

# ==================== CELL 10: Main Training Pipeline ====================
def main():
    # 1. Load data
    train_data, val_data, test_data = load_squad_split()
    # Prepare test contexts and answers for Q²
    test_contexts = [item['context'] for item in test_data]
    test_answers = [item['answers'] for item in test_data]

    # 2. Initialize model
    model = T5QGModel(load_from_checkpoint=False)

    # 3. Create dataloaders (with EGLA = True for final model)
    train_dataset = QGDataset(model.tokenizer, train_data, use_egla=True)
    val_dataset = QGDataset(model.tokenizer, val_data, use_egla=True)
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

    # 4. Supervised Fine-Tuning
    print("\n🚀 Starting Supervised Fine-Tuning (SFT)...")
    train_sft(model, train_loader, val_loader, epochs=Config.SFT_EPOCHS)

    # 5. Reinforcement Learning (SCST)
    print("\n🌟 Starting Self-Critical Sequence Training (SCST)...")
    train_rl(model, train_loader, val_loader, rl_epochs=Config.RL_EPOCHS)

    # 6. Final evaluation on test set
    print("\n📈 Final Evaluation on Held-Out Test Set...")
    test_dataset = QGDataset(model.tokenizer, test_data, use_egla=True)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    final_metrics = evaluate_model(model, test_loader)
    print("Test Set Metrics:")
    for k, v in final_metrics.items():
        print(f"  {k}: {v:.4f}")

    # Q² on test set
    q2 = q2_score(model, test_contexts, test_answers)
    print(f"  Q² Consistency: {q2:.4f}")

    # 7. (Optional) Run Ablation Study - comment out if time-consuming
    # run_ablation(train_data, val_data, test_data, test_contexts, test_answers)

    # 8. Save final model
    model.save()
    print(f"\n✅ Training complete. Model saved to {Config.MODEL_SAVE_PATH}")

if __name__ == "__main__":
    # Mount Google Drive if needed (uncomment if you want persistent storage)
    # from google.colab import drive
    # drive.mount('/content/drive')
    main()