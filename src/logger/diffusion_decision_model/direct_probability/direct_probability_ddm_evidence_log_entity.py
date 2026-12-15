from __future__ import annotations
from typing import Optional, TYPE_CHECKING
from dataclasses import dataclass, field
if TYPE_CHECKING:
    from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_log_detail_entity import direct_probability_ddm_log_detail_entity

@dataclass
class direct_probability_ddm_evidence_log_entity:

    evidence_number : Optional[int] = None
    partial_prompt : Optional[str] = None
    instruction_tokens : Optional[list[int]] = None
    partial_prompt_tokens : Optional[list[int]] = None
    final_answer_context : Optional[str] = None
    completion : Optional[str] = None
    reasoning : Optional[str] = None

    final_answer_prob : Optional[float] = 0.0
    evidence_gain_prob : Optional[float] = 0.0
   
    log_detail: Optional[direct_probability_ddm_log_detail_entity] = field(default=None,repr=False)

    def validate(self): 
        if self.evidence_number is None:
            raise Exception('evidence number required')

        if self.partial_prompt is None:
            raise Exception('partial_prompt required')

        if self.log_detail is None:
            raise Exception('log_detail required')


