"""check: the teacher driving through StudentEnv's absolute targets (to_abs) scores as through its own residuals"""
import numpy as np
import torch
import fs_joints as fj
import fs_ref as fs
import fs_teacher as T
import fs_student as S

tk = torch.load('snapshots/walk_unarmed_sym_1350.pt', map_location=T.DEV, weights_only=False)
links, skin = fs.load_model(fj.REF)
ref = T.Reference(tk['meta']['clips'], links)
teacher = T.Agent(tk['meta']['n_obs'], tk['meta']['n_act']).to(T.DEV)
teacher.load_state_dict(tk['agent'])
teacher.eval()
ev = S.student_evaluator(ref, links, skin)
env = ev.ev


class Via:          # agent.pi(agent.norm(o)): ignores the student obs, labels from the teacher
    norm = staticmethod(lambda o: o)

    @staticmethod
    def pi(o):
        return env.to_abs(teacher.pi(teacher.norm(env.tobs())), env.gidx(T.SUB))


res, _ = ev.run(Via)
print('via absolute targets: success', np.mean([v[0] for v in res.values()]))
res2, _ = T.Evaluator(ref, links, skin).run(teacher)
print('teacher own path:     success', np.mean([v[0] for v in res2.values()]))
