from src.diffusion_decision_model.direct_probability.direct_probability_diffusion_decision_model import direct_probability_diffusion_decision_model
from src.datasets.math.aime.aime_dataset_deepSeek_r1_distill_qwen_1_5B import aime_dataset_deepSeek_r1_distill_qwen_1_5B
from src.datasets.dataset_config import dataset_config
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_logger import direct_probability_ddm_logger

class direct_probability_diffusion_decision_model_aime_deepSeek_r1_distill_qwen_1_5B(direct_probability_diffusion_decision_model): 

    def __init__(self, modelname, number_of_evidence: int) -> None:
        super().__init__(modelname, number_of_evidence, batch_size = 64)
        

    def get_dataset(self) -> aime_dataset_deepSeek_r1_distill_qwen_1_5B:
        if self.dataset is None:
            config = dataset_config(self.modelname)
            config.set_max_test_dataset_size(300)
            self.dataset = aime_dataset_deepSeek_r1_distill_qwen_1_5B(config)
        return self.dataset

    def get_max_new_tokens(self) -> int:
        return 10000

    def create_logger(self, run_number) -> direct_probability_ddm_logger:
        return direct_probability_ddm_logger(log_file_name = f'logs/diffusion_decision_model/direct_probability/aime/{self.get_modelname_dir()}/run_{run_number}/direct_probability_diffusion_decision_model_aime{self.get_number_of_evidence_dir()}.csv')

for nv in [10]:
    print(f"{'*' * 100}  Number Of Evidence {nv}  {'*' * 100}")
    t = direct_probability_diffusion_decision_model_aime_deepSeek_r1_distill_qwen_1_5B(modelname='deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', number_of_evidence=nv)
    t.run(run_number=3)
    t.baseline_features_extractor(run_number=3)
    print(f"{'*' * 210}")
