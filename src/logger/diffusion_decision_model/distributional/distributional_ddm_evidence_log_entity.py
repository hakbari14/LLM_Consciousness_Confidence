from __future__ import annotations
from typing import Optional, TYPE_CHECKING
from dataclasses import dataclass, field
if TYPE_CHECKING:
    from src.logger.diffusion_decision_model.distributional.distributional_ddm_final_answer_log_entity import distributional_ddm_final_answer_log_entity

@dataclass
class distributional_ddm_evidence_log_entity:

    ID : Optional[int] = None
    number : Optional[int] = None

    final_answer_prob : Optional[float] = 0.0
    final_answer_loss : Optional[float] = 0.0
    cross_answer_attraction : Optional[float] = 0.0
    evidence_gain : Optional[float] = 0.0
    evidence_gain_loss : Optional[float] = 0.0
    attraction_gain : Optional[float] = 0.0
   
    final_answer_log_entity: Optional[distributional_ddm_final_answer_log_entity] = field(default=None,repr=False)

    def validate(self): 
        if self.ID is None:
            raise Exception('evidence_ID required')
        if self.number is None:
            raise Exception('evidence number required')

        if self.final_answer_log_entity is None:
            raise Exception('final_answer_log_entity required')

