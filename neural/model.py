"""DreamCoder Light - Neural Synthesizer Model

LSTM Encoder-Decoder with Attention for program synthesis.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocab import vocab_size, PAD_IDX, SOS_IDX, EOS_IDX


class ExampleEncoder(nn.Module):
    """Encodes I/O examples into a context vector."""

    def __init__(self, hidden_size: int = 256, num_layers: int = 2):
        super().__init__()
        self.hidden_size = hidden_size

        # Embed integers (inputs/outputs can be any integer, use embedding)
        # We'll handle this by clamping to a reasonable range
        self.embed = nn.Embedding(256, hidden_size // 2, padding_idx=0)

        self.lstm = nn.LSTM(
            hidden_size // 2,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )

        # Project bidirectional output
        self.proj = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, examples: torch.Tensor) -> tuple[torch.Tensor, tuple]:
        """Encode examples.

        Args:
            examples: (batch, seq_len) integer tensor

        Returns:
            outputs: (batch, seq_len, hidden_size)
            hidden: (h_n, c_n) for decoder init
        """
        # Clamp to embedding range and shift to positive
        x = examples.clamp(-127, 127) + 128
        x = self.embed(x)

        outputs, (h_n, c_n) = self.lstm(x)
        outputs = self.proj(outputs)

        # Combine bidirectional hidden states
        # h_n: (num_layers * 2, batch, hidden)
        num_layers = h_n.size(0) // 2
        h_n = h_n.view(num_layers, 2, -1, self.hidden_size)
        h_n = h_n.sum(dim=1)  # (num_layers, batch, hidden)
        c_n = c_n.view(num_layers, 2, -1, self.hidden_size)
        c_n = c_n.sum(dim=1)

        return outputs, (h_n, c_n)


class Attention(nn.Module):
    """Bahdanau-style attention."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.W1 = nn.Linear(hidden_size, hidden_size)
        self.W2 = nn.Linear(hidden_size, hidden_size)
        self.V = nn.Linear(hidden_size, 1)

    def forward(
        self,
        decoder_hidden: torch.Tensor,  # (batch, hidden)
        encoder_outputs: torch.Tensor,  # (batch, seq_len, hidden)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute attention weights and context.

        Returns:
            context: (batch, hidden)
            attn_weights: (batch, seq_len)
        """
        # decoder_hidden: (batch, hidden) -> (batch, 1, hidden)
        decoder_hidden = decoder_hidden.unsqueeze(1)

        # Score: (batch, seq_len, 1)
        score = self.V(torch.tanh(self.W1(encoder_outputs) + self.W2(decoder_hidden)))
        score = score.squeeze(-1)  # (batch, seq_len)

        attn_weights = F.softmax(score, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs)
        context = context.squeeze(1)  # (batch, hidden)

        return context, attn_weights


class ProgramDecoder(nn.Module):
    """Decodes context into program tokens."""

    def __init__(
        self,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embed = nn.Embedding(vocab_size(), hidden_size, padding_idx=PAD_IDX)

        self.lstm = nn.LSTM(
            hidden_size * 2,  # embedding + context
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.attention = Attention(hidden_size)
        self.out = nn.Linear(hidden_size * 2, vocab_size())

    def forward(
        self,
        input_token: torch.Tensor,  # (batch,) or (batch, 1)
        hidden: tuple[torch.Tensor, torch.Tensor],
        encoder_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple]:
        """Decode one step.

        Returns:
            logits: (batch, vocab_size)
            hidden: updated hidden state
        """
        if input_token.dim() == 1:
            input_token = input_token.unsqueeze(1)

        embedded = self.embed(input_token)  # (batch, 1, hidden)

        # Attention over encoder outputs
        h_top = hidden[0][-1]  # top layer hidden state
        context, _ = self.attention(h_top, encoder_outputs)
        context = context.unsqueeze(1)  # (batch, 1, hidden)

        # Concatenate embedding and context
        lstm_input = torch.cat([embedded, context], dim=-1)

        output, hidden = self.lstm(lstm_input, hidden)

        # Combine output and context for prediction
        output = torch.cat([output.squeeze(1), context.squeeze(1)], dim=-1)
        logits = self.out(output)

        return logits, hidden


class Seq2SeqSynthesizer(nn.Module):
    """Full Encoder-Decoder model for program synthesis."""

    def __init__(self, hidden_size: int = 256, num_layers: int = 2):
        super().__init__()
        self.encoder = ExampleEncoder(hidden_size, num_layers)
        self.decoder = ProgramDecoder(hidden_size, num_layers)
        self.hidden_size = hidden_size

    def forward(
        self,
        examples: torch.Tensor,  # (batch, example_len)
        target: torch.Tensor,  # (batch, target_len) with SOS at start
        teacher_forcing_ratio: float = 1.0,
    ) -> torch.Tensor:
        """Forward pass with teacher forcing.

        Returns:
            logits: (batch, target_len, vocab_size)
        """
        target_len = target.size(1)

        # Encode
        encoder_outputs, hidden = self.encoder(examples)

        # Decode
        outputs = []
        input_token = target[:, 0]  # SOS

        for t in range(1, target_len):
            logits, hidden = self.decoder(input_token, hidden, encoder_outputs)
            outputs.append(logits)

            # Teacher forcing or use predicted token
            if torch.rand(1).item() < teacher_forcing_ratio:
                input_token = target[:, t]
            else:
                input_token = logits.argmax(dim=-1)

        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def generate(
        self,
        examples: torch.Tensor,  # (1, example_len) - single example
        max_len: int = 64,
        beam_size: int = 10,
    ) -> list[list[int]]:
        """Generate programs using beam search.

        Returns:
            List of token index sequences (top beam_size candidates)
        """
        self.eval()

        # Encode
        encoder_outputs, hidden = self.encoder(examples)

        # Beam search
        # Each beam: (log_prob, token_sequence, hidden)
        beams = [(0.0, [SOS_IDX], hidden)]
        completed = []

        for _ in range(max_len):
            candidates = []

            for log_prob, seq, hidden in beams:
                if seq[-1] == EOS_IDX:
                    completed.append((log_prob, seq))
                    continue

                input_token = torch.tensor([seq[-1]], device=examples.device)
                logits, new_hidden = self.decoder(input_token, hidden, encoder_outputs)
                log_probs = F.log_softmax(logits, dim=-1)

                # Top-k next tokens
                topk_log_probs, topk_indices = log_probs.topk(beam_size)

                for i in range(beam_size):
                    new_log_prob = log_prob + topk_log_probs[0, i].item()
                    new_seq = seq + [topk_indices[0, i].item()]
                    candidates.append((new_log_prob, new_seq, new_hidden))

            if not candidates:
                break

            # Keep top beam_size candidates
            candidates.sort(reverse=True, key=lambda x: x[0])
            beams = candidates[:beam_size]

        # Add remaining beams to completed
        completed.extend((lp, seq) for lp, seq, _ in beams)
        completed.sort(reverse=True, key=lambda x: x[0])

        return [seq for _, seq in completed[:beam_size]]
