"""いまページに載っているモデル（長い文で学習したもの）を、同じ確認用の文で測る"""
s = open("/tmp/kuchi/exp2_run.py", encoding="utf-8").read(); exec(s[:s.index("def moving():")])
m = k.load_reader(f"{B}/model.pt"); print("いまのページのモデル 損失", f3(vl(m)), " 誤り", f3(cers(m)), flush=True)
S1 = {n: p.detach().cpu() for n, p in m.state_dict().items()}; m.load_state_dict({n: (S0[n] + S1[n]) / 2 if S1[n].is_floating_point() else S1[n] for n in S1}); print("元と半々 損失", f3(vl(m)), " 誤り", f3(cers(m)), flush=True)
