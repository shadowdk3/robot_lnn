from typing import Protocol
import torch.nn as nn
from ncps.torch import CfC
from ncps.wirings import AutoNCP
import torch
from pathlib import Path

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
            in_features = 32                    # The model receives 21 values per time step
            units = wiring                      # Uses the previously created sparse wiring
            batch_first=True                    # Tells PyTorch that the batch dimension comes first
                                                # [batch_size, sequence_length, input_features]
                                                # [64, 20, 21]
            return_sequences=True               # Returns an output at every time step, not only the final time step.
                                                # Input:  [64, 20, 21]
                                                # Output: [64, 20, 4]
                                                # The 4 comes from cfc_output_units.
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
        Output shapes:
            x:       [64, 20, 21]
            seq_out: [64, 20, 4]
            next_hx: depends on CfC implementation
        """
        seq_out, next_hx = self.cfc(x, hx)
        
        # Convert to Robot Commands
        # Applies the linear output head to every time step
        # [cmd_v, cmd_w]
        cmd_seq = self.head(seq_out)
        
        # cmd_seq = robot control commands
        # next_hx = updated liquid-network state
        return cmd_seq, next_hx
    
def load_model(ckpt_path: Path, device: torch.device) -> tuple[ObstacleCfCModel, object]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = ObstacleCfCModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg