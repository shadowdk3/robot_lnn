from typing import Protocol
import torch.nn as nn
from ncps.torch import CfC
from ncps.wirings import AutoNCP
import torch
from pathlib import Path
from dataclasses import asdict, is_dataclass
from typing import Any, Protocol

class CfCModelConfig(Protocol):
    in_features: int            # Number of input values per time step, default 21
    out_features: int           # Number of final control outputs, default 2, cmd_v, cmd_w
    cfc_units: int              # Number of internal CfC units
    cfc_output_units: int       # Number of values emitted from the CfC sequence module
    cfc_sparsity: float         # Controls how sparsely neurons are connected
                                # A value of 0.5 means roughly half of the possible neuron connections are skippe

# Creates a PyTorch neural-network model
class ObstacleCfCModel(nn.Module):
    """Liquid CfC + AutoNCP sequence controller for [cmd_v, cmd_w]."""

    def __init__(self, cfg: CfCModelConfig) -> None:
        super().__init__()  # Initializes the base nn.Module
        """
        This creates a sparse AutoNCP structure
        
        sparse wiring:
        Fewer unnecessary connections.
        It may improve generalization.
        It can reduce computational cost.
        
        e.g:
            cfc_units = 32                  # 32 internal units
            cfc_output_units = 4            # 4 output units
            cfc_sparsity = 0.5              # 50% sparsity
        """
        wiring = AutoNCP(
            units=cfg.cfc_units,
            output_size=cfg.cfc_output_units,
            sparsity_level=cfg.cfc_sparsity,
        )
        
        """
        Create the CfC Module
        
        e.g:
            in_features = 32                    # The model receives 32 values per time step
            units = wiring                      # Uses the previously created sparse wiring
            batch_first=True                    # Tells PyTorch that the batch dimension comes first
                                                # [batch_size, sequence_length, input_features]
                                                # [32, 20, 32]
            return_sequences=True               # Returns an output at every time step, not only the final time step.
                                                # Input:  [batch_size, seq_len, in_features]      
                                                # e.g. [32, 20, 32]
                                                # Output: [batch_size, seq_len, cfc_output_units]
                                                # e.g. [32, 20, 4]
        """                                    
        self.cfc = CfC(
            input_size=cfg.in_features,
            units=wiring,
            batch_first=True,
            return_sequences=True,
        )

        # Create the Final Linear Layer
        # nn.Linear is also called a fully connected layer or output head.
        # This layer converts 4 CfC features into 2 control outputs
        # The calculation for each time step is:
        # output = weight × input + bias
        self.head = nn.Linear(cfg.cfc_output_units, cfg.out_features)

    # forward defines what happens when the model receives input.
    # x: input sequence
    # hx: previous internal state
    def forward(
        self, x: torch.Tensor, hx: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        1. x enters the CfC network
        2. The network processes all sequence steps
        3. hx gives it the previous memory state.
        4. It returns sequence output and updated state.
        
        With an old state, the network continues from the previous memory:
            hx = previous_state
            
        Args:
            x:  Input sequence tensor of shape [B, T, in_features].
            hx: Optional prior hidden state for stateful/streaming inference.

        Returns:
            cmd_seq: Predicted commands of shape [B, T, out_features].
            next_hx: Updated CfC hidden state (tensor or tuple depending on ncps version).
        """
        seq_out, next_hx = self.cfc(x, hx)
        
        # Convert to Robot Commands
        # Applies the linear output head to every time step
        # [cmd_v, cmd_w]
        cmd_seq = self.head(seq_out)
        
        # cmd_seq = robot control commands
        # next_hx = updated liquid-network state
        return cmd_seq, next_hx
    
def _config_from_ckpt(raw_cfg: Any) -> CfCModelConfig:
    """Support checkpoints saved with either a TrainConfig instance or a plain dict."""
    if isinstance(raw_cfg, dict):
        from types import SimpleNamespace

        return SimpleNamespace(**raw_cfg)  # type: ignore[return-value]
    return raw_cfg

def load_model(ckpt_path: Path, device: torch.device) -> tuple[ObstacleCfCModel, object]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_cfg = ckpt["config"]
    cfg = _config_from_ckpt(raw_cfg)
    model = ObstacleCfCModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, asdict(cfg) if is_dataclass(cfg) else cfg