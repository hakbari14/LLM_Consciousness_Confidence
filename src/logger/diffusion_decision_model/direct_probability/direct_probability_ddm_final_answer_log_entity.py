from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, TYPE_CHECKING
if TYPE_CHECKING:
    from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_log_detail_entity import direct_probability_ddm_log_detail_entity
    from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_log_entity import direct_probability_ddm_log_entity

@dataclass
class direct_probability_ddm_final_answer_log_entity:

    ID : Optional[int] = None
    final_answer : Optional[str] = None
    compared_final_answer : Optional[str] = None
    accuracy : Optional[bool] = None
    
    # Global Features (5)
    total_ig: Optional[float] = None
    mean_ig: Optional[float] = None
    std_ig: Optional[float] = None
    max_ig: Optional[float] = None
    min_ig: Optional[float] = None

    # Distributional Features (3)
    ig_entropy: Optional[float] = None
    effective_number: Optional[float] = None
    top_3_ig_ratio: Optional[float] = None

    # Temporal Features (4)
    early_ig: Optional[float] = None
    middle_ig: Optional[float] = None
    late_ig: Optional[float] = None
    ig_slope: Optional[float] = None

    # Stability Features (3)
    ig_variance: Optional[float] = None
    negative_ig_ratio: Optional[float] = None
    ig_sign_changes: Optional[int] = None

    # Dynamic Feature (1)
    linear_fit_r2: Optional[float] = None

    # Autocorrelation Feature (1)
    ig_autocorrelation_lag_1: Optional[float] = None

    num_rollouts: Optional[int] = None
    num_evidence: Optional[int] = None

    self_consistency_list: List[direct_probability_ddm_log_detail_entity] = field(default_factory=list)
    log_entity: Optional[direct_probability_ddm_log_entity] = field(default=None,repr=False)

    def add_self_consistency_list(self, log_detail: direct_probability_ddm_log_detail_entity):
        self.self_consistency_list.append(log_detail)

    def validate(self): 
        if self.ID is None:
            raise Exception('final_answer_ID is required')

        if self.log_entity is None:
            raise Exception('log_entity is required')

        if self.final_answer is None:
            raise Exception('final answer is required')
        
        if self.self_consistency_list is None or len(self.self_consistency_list) == 0:
            raise Exception('self_consistency list empty')
            
        for e in self.self_consistency_list: 
            e.validate()

