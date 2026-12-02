from src.logger.diffusion_decision_model.distributional.distributional_ddm_log_detail_entity import distributional_ddm_log_detail_entity
from src.logger.diffusion_decision_model.distributional.distributional_ddm_evidence_log_entity import distributional_ddm_evidence_log_entity
from dataclasses import dataclass
from typing import Optional

@dataclass
class distributional_ddm_prompt_entity:

    sample : Optional[distributional_ddm_log_detail_entity] = None

    evidence_number : Optional[int] = None
    evidence_log_on_create : Optional[distributional_ddm_evidence_log_entity] = None
    
    partial_prompt : Optional[str] = None
    partial_prompt_tokens : Optional[list] = None
