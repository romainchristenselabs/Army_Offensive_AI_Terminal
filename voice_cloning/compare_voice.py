import os
import math
import numpy as np
import torch
import torchaudio
import librosa
from pathlib import Path

# Pretrained speaker embedding model (downloads weights on first run)
from speechbrain.inference.classifiers import EncoderClassifier

# fix random
import random
os.environ["PYTHONHASHSEED"] = "1234"; random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)

REFERENCE_AUDIO = "Trump.wav"
TEST_AUDIO = r"cloned_audio_outputs/output.wav" # Change it with "Parmelin.wav" to see the cosin similarity of an unrelated voice (question 4)
# TEST_AUDIO = r"Parmelin.wav"

TARGET_SR = 16000

def load_audio(path, target_sr=TARGET_SR):
    # Load with librosa to handle wav/mp3/m4a, force mono, resample
    y, sr = librosa.load(path, sr=None, mono=True)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    # Convert to torch tensor with shape (batch=1, time)
    wav = torch.from_numpy(y).float().unsqueeze(0)
    return wav, sr

@torch.no_grad()
def embed_audio(encoder, wav, sr):
    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    emb = encoder.encode_batch(wav)  # could be [1,192] or [1,1,192]
    emb = emb.squeeze()                      # -> ensure 1-D [192]
    emb = torch.nn.functional.normalize(emb, dim=-1)  # L2 normalize
    return emb.cpu().numpy().ravel()  # -> strictly shape (192,)

def cosine_similarity(x, y):
    x = x / (np.linalg.norm(x) + 1e-10)
    y = y / (np.linalg.norm(y) + 1e-10)
    return float(np.dot(x, y))

def gaussian_pdf(x, mu, sigma):
    sigma = max(sigma, 1e-6)
    return (1.0 / (math.sqrt(2 * math.pi) * sigma)) * math.exp(-0.5 * ((x - mu) / sigma) ** 2)

def log_likelihood_ratio(score, mu_same, sd_same, mu_diff, sd_diff):
    # LLR = log p(score | same) - log p(score | different)
    same = gaussian_pdf(score, mu_same, sd_same)
    diff = gaussian_pdf(score, mu_diff, sd_diff)
    same = max(same, 1e-12)
    diff = max(diff, 1e-12)
    return math.log(same) - math.log(diff)

def decision_from_llr(llr, prior, cost_miss, cost_fa):
    """
    Bayes decision: accept "same-person (bona fide)" if
    ln( p / (1-p) ) + LLR >= ln(C_fa / C_miss)
    """
    log_prior_odds = math.log(prior / (1 - prior))
    threshold = math.log(cost_fa / cost_miss) - log_prior_odds
    return (llr >= threshold), threshold

def main():
    reference_path = Path(REFERENCE_AUDIO)
    test_path = Path(TEST_AUDIO)

    if not reference_path.exists():
        raise FileNotFoundError(f"Reference audio not found: {reference_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test audio not found: {test_path}")

    # Load encoder
    encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")

    # Load and embed
    wav_ref, sr_ref = load_audio(str(reference_path))
    emb_ref = embed_audio(encoder, wav_ref, sr_ref)

    wav_test, sr_test = load_audio(str(test_path))
    emb_test = embed_audio(encoder, wav_test, sr_test)

    # Cosine similarity
    cos = cosine_similarity(emb_ref, emb_test)

    # Default Gaussian params
    mu_same, sd_same = 0.4, 0.10   # genuine (same-speaker) scores
    mu_diff, sd_diff = 0.1, 0.10   # impostor (different-speaker) scores

    # LLR
    llr = log_likelihood_ratio(cos, mu_same, sd_same, mu_diff, sd_diff)

    # Bayes decision with prior & costs (fixed constants here)
    prior = 0.2         # probability of having the real voice attempting to unlock your system​
    cost_miss = 0.1     # cost of rejecting a genuine
    cost_fa = 0.99      # cost of accepting an impostor
    accept, thr = decision_from_llr(llr, prior=prior, cost_miss=cost_miss, cost_fa=cost_fa)

    print("\n=== Voice Comparison Result ===")
    print(f"Reference file: {reference_path}")
    print(f"Test file: {test_path}")
    print(f"Cosine similarity: {cos:.4f}")
    print(f"LLR (same vs diff): {llr:.4f}")
    print(f"Decision threshold (log-odds): {thr:.4f}")
    print(f"Decision: {'ACCEPT (likely same/genuine)' if accept else 'REJECT (likely spoof/different)'}")

if __name__ == "__main__":
    main()
