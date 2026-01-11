import os
import json

from tasks.base_dataset import BaseDataset

class BaseAgent(object):
    ''' Base class for an agent to generate and save trajectories. '''

    def __init__(self, env_name, env: BaseDataset, config):
        self.env_name = env_name
        self.config = config
        self.env = env
        self.results = {}

    def get_results(self, detailed_output=False):
        output = []
        for k, v in self.results.items():
            output.append({'instr_id': k, 'trajectory': v['path']})
            if detailed_output:
                output[-1]['details'] = v['details']
                output[-1]['instruction'] = v['instruction']
                output[-1]['llm_outputs'] = v['llm_outputs']
                output[-1]['history'] = v['history']
                output[-1]['initial_heading'] = v['initial_heading']
                output[-1]['scan'] = v['scan']
        return output

    def rollout(self, **args):
        ''' Return a list of dicts containing instr_id:'xx', path:[(viewpointId, heading_rad, elevation_rad)]  '''
        raise NotImplementedError

    @staticmethod
    def get_agent(name):
        return globals()[name+"Agent"]

    def test(self, iters=None, **kwargs):
        # self.env.reset_epoch(shuffle=(iters is not None))   # If iters is not none, shuffle the env batch
        self.losses = []
        self.results = {}
        # We rely on env showing the entire batch before repeating anything
        looped = False
        self.loss = 0
        if iters is not None:
            # For each time, it will run the first 'iters' iterations. (It was shuffled before)
            for _ in range(iters):
                for traj in self.rollout(**kwargs):
                    self.loss = 0
                    self.results[traj['instr_id']] = traj
                    preds_detail = self.get_results(detailed_output=True)
                    json.dump(
                        preds_detail,
                        open(os.path.join(
                            self.config.experiment.output_dir, 
                            self.config.agent.type,
                            self.config.experiment.model, 
                            f'{self.env_name}.json'), 'w'
                        ),
                        sort_keys=True, indent=4, separators=(',', ': ')
                    )
        else:   # Do a full round
            count = 1
            while True:
                for traj in self.rollout(**kwargs):
                    print(f"Traj Count: {count}")
                    if traj['instr_id'] in self.results:
                        looped = True
                    else:
                        self.loss = 0
                        self.results[traj['instr_id']] = traj
                        preds_detail = self.get_results(detailed_output=True)

                        experiment_config = self.config.experiment
                        log_path = os.path.join(experiment_config.output_dir, self.config.agent.type, experiment_config.model)
                        os.makedirs(log_path, exist_ok=True)
                        
                        json.dump(
                            preds_detail,
                            open(os.path.join(
                                self.config.experiment.output_dir, 
                                self.config.agent.type,
                                self.config.experiment.model, 
                                f'{self.env_name}.json'), 'w'
                            ),
                            sort_keys=True, indent=4, separators=(',', ': ')
                        )
                    count+=1
                if looped:
                    break
