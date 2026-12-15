"""Build the Japanese study report from immutable run summaries."""
from pathlib import Path
import csv,json,statistics as st
ROOT=Path(__file__).resolve().parent

def fmt(x):
    return f'{float(x):.6g}'

def table(rows,headers):
    return '| '+' | '.join(headers)+' |\n|'+ '|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n'

def main():
    summary=list(csv.DictReader((ROOT/'summary.csv').open()))
    runs=list(csv.DictReader((ROOT/'runs.csv').open()))
    def cell(stage,n,mode):return next(r for r in summary if r['stage']==stage and int(r['N'])==n and r['mode']==mode)
    def gate(r):return '>6,000' if r['gate_median_censored']=='True' else f'{float(r["gate_median"]):,.0f}'
    def interval(r):
        vals=json.loads(r['gate_values']);finite=[v for v in vals if v is not None]
        return f'{min(finite):,}–'+('>6,000' if None in vals else f'{max(finite):,}') if finite else '>6,000（全て未達）'
    pieces=[r'''# ARC 非線形表現空間・共有合成・転移研究

研究日：2026年12月15日（Asia/Tokyo）。基準コミット：`d88c382a0592202f9cce76b9206348d219532017`。

## 1. 今回の結論

**数学的な非線形係数の独立性と、学習による計算の再利用を分けて前進させた。** 一次係数の既存定理を監査し、二次係数の一般上限、2ステップの全係数自由度、4時刻の二次係数が全パラメータ次元を持つ有限幅の厳密証明書、共有平方特徴族の正確な次元を得た。

その解析的に実現可能な計算群に対応させ、主研究では探索108・確認90、合計198学習区間を実行した。22組の初期値から分岐する44事前学習区間と154新規機能取得区間であり、198独立標本とは扱わない。

56状態・fresh 5 seedでは、関連する平方を先に学ぶと、新しい4乗の初回合格更新数中央値がscratchの2,000から1,000へ減少した。しかし源機能の学習1,000更新を加えると両者は2,000更新で同じである。旧機能を報酬から外すと全転移区間で旧機能の合格を失い、旧機能報酬を残すと保持した。未報酬時刻の8乗への延長は0/154合格だった。

**現時点の支持は限定された転移効果であり、幅とともに自律的共有率が上がること、再利用する機能を増やすほど追加取得費が下がること、Transformerへの優位ではない。**

## 2. 出典・既存資料の照合

指定コミットと作業開始時のGitHub main先頭は一致した。全研究索引、アーキテクチャ、総合評価、表現力・スケーリング理論、解析難易度、幅学習、ロードマップ、原資料チェックサムを実際に読み、40ファイルのGit blob SHAを照合した。履歴全体を再学習したわけではない。

完全原資料3本をLibraryから取得し、リポジトリのSHA256一覧との一致を確認した：`ARC_ANALYTIC_DIFFICULTY_20261215.zip`、`ARC_WIDTH_LEARNING_20261215.zip`、`ARC_EXPRESSIVITY_20261215.zip`。詳細は[source_audit.json](source_audit.json)。これらはGitHub上の集計資料と別物である。

既存`theory/check_scaling.py`を再実行し、14/28/56/112/224状態で最大係数誤差5.440092820663267e-15を再現した。[baseline_scaling_check.csv](baseline_scaling_check.csv)。既存の一次dT定理、純粋べき乗の最小深度、歩道数、条件付き射影式は仮定の下で妥当だった。一次係数のパラメータ比が1へ近づく結果では、入力次元と時間も幅とともに増えている。

## 3. 数学量・測定量の変数表

|記号|意味・定義|SI単位|定義域・前提|型|
|---|---|---|---|---|
|N,P|状態幅、密結合パラメータ数P=N²|1|N≥14、整数|スカラー|
|W|唯一の共有結合行列|1|有限実数N×N|行列|
|d,E,x|独立入力次元、固定配置、独立入力|1|1≤d≤N−2、EはN×d、xは原点近傍|整数・行列・ベクトル|
|h_t,t,T|状態、内部時刻、有限観測時間|1|h₀=Ex、整数0≤t≤T|ベクトル・整数|
|r,o_t|固定差分読み出し、rᵀh_t|1|rの12番=1/√2、13番=−1/√2|ベクトル・スカラー|
|φ,z|指定活性化、その入力|1|中央分岐はz+z²/2、z∈[-1/2,1/2]|関数・スカラー|
|q,M_q|保持するTaylor次数、非定数単項式数binom(d+q,q)−1|1|正整数|整数|
|F,J_F,𝒟|係数写像、その重みヤコビアン、最大局所階数|1|有限時刻・有限係数の指定|写像・行列・整数|
|A_s,H_t,c_t|W^sE、出力の入力Hessian、一次係数|1|A_sはN×d、H_tは対称d×d、c_tはd次元|行列・ベクトル|
|Q_d|対称Hessianの要素数d(d+1)/2|1|正整数|整数|
|m,K,Θ,C,Q_k|共有平方特徴数、出力数、特徴行列、出力係数、二次形式行列|1|Θはm×d、CはK×m、Q_k=Θᵀdiag(C_k)Θ|整数・行列|
|p_s,p_i|共有・個別解析構成の非ゼロ数|1|構成上限であって最小値でない|整数|
|u,v,a|学習入力の2成分、出力振幅a=0.5|1|u,v独立一様[-1,1]|実数スカラー|
|B,U,C_train|batch、更新数、主要学習MAC見積り|1|B=32、U非負整数|整数|
|y_i,ŷ_i,V_train,n|正解、予測、訓練標的の母分散推定、評価例数|1|V_train>0、n正整数|実数・整数|
|J_A,r_A,g,Π,R|旧出力重みヤコビアン、その数値階数、新損失勾配、旧出力を一次保存する射影、射影後二乗ノルム比|1|64入力プローブ、指定相対SVD閾値|行列・整数・ベクトル・比率|
|s_wall|実測経過時間|s|同時実行を含む|実数スカラー|

固定アーキテクチャは次のままである。

$$h_0=Ex,\qquad h_{t+1}=\phi(Wh_t),\qquad o_t=r^\top h_t.$$

学生は全N²要素を密なランダム直交初期値から学習する。解析回路の配置や疎性を強制しない。入力・教師の再注入、内部教師、学習可能な出力ヘッド、Attention、Gate、Routerを導入していない。

## 4. 非線形表現空間：証明済みの結果

### 4.1 独立係数の一般上限

有限時間なら原点近傍で全前活性化が中央区間に留まる。この領域では、線形変換と二次多項式合成の反復なので、全Taylor係数はWの多項式である。そのヤコビアンはTM_q行P列であるため、

$$\mathcal D\le\min\{P,\ T[\binom{d+q}{q}-1]\}.$$

従って独立に連続調整できる有限係数の次元がパラメータ数を超えて増えるという意味の超線形性は成立しない。多数の従属した機能の合成・再利用、数値的有効次元の比率改善、学習費用低下は、この上限とは別の問いである。

二次係数は以下の厳密な閉形式を持つ。

$$H_t=\sum_{s=1}^t A_s^\top\operatorname{diag}((W^{t-s})^\top r)A_s,\qquad A_s=W^sE.$$

各項の形状はd×dで対称、全量のSI単位は1。共有するWが全項に現れるため、経路ごとに独立係数を割り当てられるわけではない。[THEORY.md](THEORY.md)に同次係数再帰からの全導出を保存した。

### 4.2 2ステップで終端一次＋二次係数を全て調整できる

N≥d+2で、時刻2の一次＋二次係数空間の最大局所次元は、

$$\boxed{d+d(d+1)/2=d(d+3)/2}.$$

入力座標を内部計算に再利用し、内部入力ブロックと出力対への反対符号の結合を変える構成で達成する。係数微分の明示的右逆を与え、逆関数定理によって係数の開集合を正確に実現できると証明した。一次係数を固定して全Hessian方向を調整することも局所的に可能である。単なるFP64階数の観察ではない。

|N|d=N−2|時刻2の独立な一次＋二次係数|P|
|---:|---:|---:|---:|
|14|12|90|196|
|28|26|377|784|
|56|54|1,539|3,136|
|112|110|6,215|12,544|
|224|222|24,975|50,176|

**固定した2入力では、この二次係数容量は5で既に飽和する。** 今回の2入力学習で幅を増やして得た変化を、この係数次元増加で説明してはならない。

### 4.3 二次係数だけで全パラメータ自由度：有限幅の厳密証明書

初回Hessianは2本の入力方向のrank-one行列の差であり、最大局所次元は2d−1。時刻を1つ増やすごとに追加できる行数はQ_dなので、

$$\mathcal D_{2,T}\le\min\{P,2d-1+(T-1)Q_d\}.$$

整数重みで係数ヤコビアンを計算し、素数1009/1013で非零minorを保存した。整数minorの剰余が非零なら元の整数も非零なので、実数ヤコビアンの厳密な階数下限を与える。上限と一致する以下の値は最大局所次元そのものである。

|N|d|時刻1まで|時刻2まで|時刻3まで|時刻4まで|
|---:|---:|---:|---:|---:|---:|
|14|12|23|101|179|196=P|
|16|14|27|132|237|256=P|
|28|26|51|402|753|784=P|

この3幅では、二次係数のみでP自由度へ到達する最短観測時間は4である。さらに同じ点の一次係数を全て正確に局所固定したまま、148/200/680個の選択した二次係数を独立に調整できる。これは有限入力での旧出力保持ではない。高次係数をゼロにしておらず、任意の純二次系列の全域実現を意味しない。

完全証明、失敗・退化した整数点、全156階数計算、非零minor、独立dual-number検算は[JET_RANK.md](JET_RANK.md)、[jet_rank.csv](jet_rank.csv)、[jet_witnesses.json](jet_witnesses.json)に保存した。全幅への一般化、中心近傍の半径、特異値の大きさは未証明。

### 4.4 共有・合成が作る自由度と拘束

平方特徴を共有して、K個の出力二次形式を

$$Q_k=\Theta^\top\operatorname{diag}(C_{k,:})\Theta$$

と構成する。N≥d+2m+2Kなら、時刻2からK+1へ固定差分口から順に出せる。特徴生成、二次合成、順送りは全て同じW内で行う。これは解析教師であり学習への回路指定ではない。

固定したm個の独立特徴では、出力係数自由度はKm。特徴も可変でm≤d,K≥2なら、一般点での正確な次元は、

$$\boxed{m(d+K-1)}.$$

md+Km個の表現パラメータには特徴ごとのm個のスケール不定性がある。そのm自由度だけが核になる具体点を構成し、上限と下限を一致させた。

単一の正定値側の二次形式では次元がmd−m(m−1)/2で、第2出力の追加による増分はm(m+1)/2。新しい係数行のm要素に加え、第1出力では見えなかった特徴の回転が観測可能になる。これが共有表現を複数機能で利用することによる、具体的で厳密な自由度増加である。全WのP上限を超える話ではない。

m=dの場合、任意のK二次形式に対する欠損次元は、

$$\frac{Kd(d+1)}2-d(d+K-1)=\frac{(K-2)d(d-1)}2.$$

正定値形式を含む2形式は共通基底で表せる。3形式以上では、正定値形式で白色化した行列群の可換性が、m=dで共有できるための必要十分条件になる。従って「ランダムな二次関数を2個選べば共有の少ない対照になる」とは言えない。

遅延配線の費用まで含めた特定構成の非ゼロ数は、

$$p_s=2md+4mK+4(K-1),\qquad p_i=K(2md+4m).$$

差は(K−1)(2md−4)。特徴が密で同一の比較構成を用いた場合の数であり、最小結合数や密行列の速度の証明ではない。幅を配分した純二次係数の構成下限も得たが、入力次元や時間の同時増加を明示する必要がある。全証明と数値的精度限界は[SHARING.md](SHARING.md)に収録した。

## 5. 主学習実験の固定条件

全条件の新目標は時刻3の0.5u⁴。関連源機能は時刻2の0.5u²、無関連源機能は時刻2の0.5v²。2入力の分布、最大出力振幅、新課題、データ、初期値とminibatch列を対応させた。関連源と無関連源の次数・周辺分布・分散は母集団で等しい。各出力の実際の訓練分散でMSEを規格化する。

$$\mathrm{NMSE}=\frac{\frac1n\sum_{i=1}^n(\hat y_i-y_i)^2}{V_{\rm train}}.$$

解析教師は関連6非ゼロ、無関連16非ゼロで幅14に実現できる。したがって全学生幅で表現可能である。学生へ教師の重みを転写しない。6/16は構成上限で、最小性の証明ではない。

探索：幅14/28/56/112、各3 seed。確認：幅14/56、各5 fresh seed。確認条件と閾値も最初のPLAN.mdで固定し、探索結果から選ばなかった。各stageで2048 train、512 validation、2048 test。データseed2026121501/2026121601、学生seed2026121511–13/2026121611–15。異なるstageは新データ、同stage内のseedは同データを共有する。

源機能1000更新、取得6000更新、early stoppingなし。FP64、batch32、Horizon3、NumPy BPTT、Adam lr0.001、global clip1、直交初期値gain1。転移時に持ち越すのはWだけでAdamはリセット。検証の各活動出力NMSE≤0.01への初回観測時刻と、最終test合否を別々に保存。後で合格を失う例も残した。

## 6. 主実験の結果

### 6.1 同じ新機能への転移：探索

各値は3 seedの初回観測合格更新数中央値。事前学習1000はこの表に含めず、後の総費用で加算する。
''']
    rows=[]
    for n in (14,28,56,112):
        rows.append([n]+[gate(cell('explore',n,m)) for m in ('scratch_target','transfer_related','transfer_unrelated','retain_related','joint_related')])
    pieces.append(table(rows,['N','初期値から新規のみ','関連事前→新規のみ','無関連事前→新規のみ','関連事前→旧＋新','初期値から関連旧＋新']))
    pieces.append('''
幅増加による更新数改善は単調ではない。例えば関連転移の中央値は14→28→56→112で1,500→1,000→1,000→2,000である。

### 6.2 新データ・5 seedによる確認

未達を6000での成功へ置換しない。「>6,000」を含む範囲は打切りを示す。testは固定最終重みで評価し、最良test checkpointを選んでいない。
''')
    names={'scratch_target':'新規初期値','transfer_related':'関連事前→新規のみ','transfer_unrelated':'無関連事前→新規のみ','joint_related':'初期値から旧＋新','retain_related':'関連事前→旧＋新','retain_unrelated':'無関連事前→旧＋新','joint_unrelated':'初期値から無関連旧＋新'}
    rows=[]
    for n in (14,56):
        for m in ('scratch_target','transfer_related','transfer_unrelated'):
            r=cell('confirm',n,m)
            rows.append([n,names[m],gate(r),interval(r),f'{r["test_target_pass_count"]}/5',fmt(r['test_target_nmse_median']),f'{fmt(r["test_target_nmse_min"])}–{fmt(r["test_target_nmse_max"])}'])
    pieces.append(table(rows,['N','条件','取得更新数中央値','更新数範囲','最終新機能合格','最終test NMSE中央値','test NMSE範囲']))
    pieces.append(r'''
56状態では関連転移がscratch・無関連転移より5/5対応seedで早く初回合格し、事前に定めたH2の記述的判定をPASSした。ただし最終testの合格は4/5で、1 seedは合格を失った。統計的な普遍則とはしない。

14状態のH2はFAIL。関連事前学習自体の最終test合格が3/5、無関連事前が4/5で「全source合格」の前提を満たさず、無関連転移の最終新機能合格も2/5だった。関連転移の初回到達は5/5で早かったが、取得済み旧機能の再利用という厳しい判定を緩めない。

### 6.3 旧機能保持と報酬

''')
    rows=[]
    for n in (14,56):
        for m in ('transfer_related','retain_related','joint_related','retain_unrelated','joint_unrelated'):
            r=cell('confirm',n,m)
            rows.append([n,names[m],gate(r),f'{r["test_source_pass_count"]}/5',f'{r["test_target_pass_count"]}/5',fmt(r['test_source_nmse_median']),fmt(r['test_target_nmse_median'])])
    pieces.append(table(rows,['N','条件','活動出力全ての初回合格','旧機能test合格','新機能test合格','旧test NMSE中央値','新test NMSE中央値']))
    pieces.append(r'''
全主研究のtarget-only転移44区間では旧機能の最終合格0/44。事前にsourceを合格していた41区間だけでも0/41。旧機能損失を残すretention44区間では旧機能44/44合格した。元々未合格だったsourceを後続学習で獲得したケースも含むので、保持条件付きの分母を区別する。

「現在の学習をうまく進めれば以前の機能は自動的に残る」は、この条件では支持されない。今回は複雑な報酬探索器を使わず、旧出力と新出力の規格化MSEを等重みで使うだけで保持できた。関連・無関連のjoint条件は最終的な制約関係が違うため、差を再利用の因果証明とはしない。

### 6.4 合成の未知延長：否定的結果

関連教師の解析解なら時刻4で0.5u⁸が出る。しかし時刻2/3を学習した学生が同じ反復平方回路を形成する保証はない。未報酬時刻4の最終test評価は154取得区間すべて不合格、最良でもNMSE0.362453だった。関連retention条件でも不合格。

これは反復平方を表現できないという結果ではない。所与の有限出力を学習することが、その後の計算規則の自律的獲得を保証しないという観測である。一般的な全ての未知合成のテストとは扱わない。

## 7. 更新数・総演算量・実時間の分離

主要学習演算の見積りは、

$$C_{\rm train}=3BN^2TU.$$

前向き、状態随伴、重み勾配の3種類の密積を数え、活性化、Adam、初期化、評価、診断、保存を除くMAC代理量である。実行時間と同一ではない。すべてcountなのでSI単位1で整合する。

56状態の確認では、scratchは2,000更新、関連転移は追加1,000更新。関連源機能を作る1,000更新を含めると、両方とも主要MAC中央値1,806,336,000で同じ。既存機能をすでに持っている場合の追加費用削減と、それを今から作る総費用の削減を混同しない。

同じ56状態で初期値から関連旧＋新を同時学習した場合、初回全出力合格中央値は1,500更新、主要MACは1,354,752,000。現在の単一追加機能では、段階学習が最小総費用とは言えない。複数追加機能で事前学習を回収できるかは未検証。

幅56の関連転移追加1,000更新は、幅14の2,000更新の8倍の主要MACを要する。幅とともに更新数が減っても、総計算費用が減るとは限らない。

同一総MAC（幅14・6000更新相当）の探索scratch検証NMSE中央値は、幅14/28/56/112で0.007183/0.046743/0.102266/0.169829。転移では幅56/112の源機能1000更新だけでその予算を超えるため、比較を「対象外」とした。[budget_comparisons.csv](budget_comparisons.csv)に全条件を保存。

ハードウェア：Intel Xeon Platinum 8573C、CPU FP64、batch32、NumPy2.3.5、OpenBLAS0.3.30、各worker BLAS1 thread、3 worker、JITなし。`/proc/cpuinfo`の表示は約2.300GHzだが、実効動作クロックは未測定。主198区間の実行バッチ経過は178.460秒。並行計算と評価を含む実時間で、推論速度ベンチマークや過去AMD環境との比較ではない。

''')
    rows=[]
    for n in (14,56):
        for m in ('scratch_target','transfer_related','retain_related'):
            r=cell('confirm',n,m)
            rows.append([n,names[m],fmt(r['elapsed_seconds_median']),fmt(r['elapsed_seconds_min'])+'–'+fmt(r['elapsed_seconds_max'])])
    pieces.append(table(rows,['N','6000更新の取得区間','実時間中央値[s]','範囲[s]']))
    pieces.append(r'''
## 8. ヤコビアン・勾配・因果介入

64個の固定検証入力を用い、初期・source最終・取得最終を含む242重み状態について旧出力ヤコビアンを診断した。相対特異値閾値1e-8と1e-3の数値階数、全特異値、stable rank、entropy effective rank、旧新損失勾配cosine、射影後勾配比を保存した。係数の厳密有限体階数とは異なる指標である。

$$R=\|\Pi g\|^2/\|g\|^2,\qquad \mathbb E[R]=1-r_A/P\quad\text{（等方仮定下のみ）}.$$

確認実験の関連source終了時、閾値1e-8でR中央値はN14で0.5654（範囲0.4491–0.6173）、N56で0.8966（0.8942–0.9012）。対応する等方モデルの値の中央値は0.8469/0.9943。幅増加で局所的に新損失を進めやすい方向が増えた観測と整合するが、等方式を実勾配の予測として代用できない。N14はsource未達を含むことにも注意する。

時刻2の読み出しを変えない状態方向に介入し、次の出力の変化を確認した。現在出力の最大変化は1.11e-16。ノルムを合わせた乱数方向も対照に保存した。ただし最も次出力に影響する方向を選ぶ感度診断なので、これだけで平方回路の再利用や共有率を同定したとは言えない。学習には介入・射影を使っていない。

## 9. 独立検証

- 固定解析教師を直接式と比較：最大絶対誤差9.44e-16。
- 手書きBPTTを独立順伝播の中央差分で36方向検算：最大絶対差4.15e-9、基準化差2.22e-9。
- 全198モデル、全保存checkpointのtrain/validationと最終testを独立順伝播で再計算：7,870,464入力・checkpoint対、最大NMSE差1.42e-14、合格時刻不一致0。
- scalar `math.fsum`による別順序の再計算：最大出力差1.14e-15。
- 242状態の出力重みヤコビアン中央差分：最大相対L2差1.72e-8。
- 係数微分右逆、Hessian閉形式、共有回路の独立チェックを保存。有限体証明書は全156minorを再検算し、14状態は独立dual-numberで全196結合方向も検算した。

独立した全学習履歴の最適化再実行を行ったとは主張しない。数値検証は証明を置き換えず、再現した有限体非零minorは厳密な存在証明の一部となる。

## 10. 関連する一次研究

1. Kileel, Trager & Bruna, *On the Expressive Power of Deep Polynomial Neural Networks*, NeurIPS2019, [arXiv:1905.12207](https://arxiv.org/abs/1905.12207)。§3.3 Lemma11の係数写像とgeneric Jacobian rankという方法論を参照した。非共有の斉次多項式ネットワークの幅公式をARCへ代入していない。
2. Allen-Zhu, Li & Song, *On the Convergence Rate of Training Recurrent Neural Networks*, NeurIPS2019, [arXiv:1810.12065](https://arxiv.org/abs/1810.12065)。十分な幅が訓練を容易にする別の機構を示す。ReLU、逐次入力、入出力写像などがARCと異なるため、ARCの保証ではない。
3. Du et al., *Few-Shot Learning via Learning the Representation, Provably*, ICLR2021, [arXiv:2002.09434](https://arxiv.org/abs/2002.09434)。共通表現だけでなく源課題の多様性・標的方向の被覆等の条件が重要で、サンプル効率と更新・MAC効率を区別する。
4. Yu et al., *Gradient Surgery for Multi-Task Learning*, NeurIPS2020, [arXiv:2001.06782](https://arxiv.org/abs/2001.06782)。勾配干渉の診断と関係するが、負のcosineだけを唯一の原因とせず、今回は複雑な勾配加工を学習へ導入しなかった。

## 11. H / T / D / C / U

|項目|今回の判断|
|---|---|
|H：反証可能仮説|二次係数の独立性、関連源学習による新機能の取得費低減、旧機能保持、未報酬合成延長を別仮説とした。|
|T：最小検証|主探索3seed/幅、確認fresh5seed/幅。固定予算・NMSE0.01・停止条件を事前に保存。有限体証明は有効な1証明書で存在下限を示す問題で、学習のseed数とは別。|
|D：判定|係数定理と指定3幅の全二次rankはPASS。主H2は確認N56 PASS、N14 FAIL。未知延長はこの条件でFAIL。学習共有率の増加、一般スケーリング、Transformer同品質優位はUNCERTAIN。|
|C：対立仮説|入力方向の選択、初期化と条件数、課題相関、source品質、joint制約の難易度差、出力時刻への補間、反復の不安定性。|
|U：不確かさ|seed差、2個のデータ集合、単一課題族、有限test、観測グリッド、打切り、SVD閾値、中央近傍半径、実時間の競合。校正済み合成測定モデルがないため合成標準不確かさu_cと包含係数kは未推定。丸め差・標本範囲・打切りを別に報告し、根拠のない±値を作らない。|

## 12. 学際的な利用先と次の研究

|分野|今回得たもの|転用先|
|---|---|---|
|代数幾何・計算代数|係数像の次元、厳密minor|他の共有重みネットワークの表現容量監査|
|非線形制御・システム同定|複数時刻で不可観測な方向が見える現象|内部機構を固定せず観測時刻を選ぶ実験設計|
|継続学習・数値最適化|転移費用、保持損失、勾配射影診断|既存機能を残して新機能を学ぶ報酬設計|
|計算機アーキテクチャ|更新数とN²密演算費用の分離|演算予算・batch・精度を揃えた効率比較|

現在地は「非線形係数の自由度を証明し、限定課題で転移を測定した段階」。次は入力方向だけを先に学ぶ線形sourceを対照にし、その後、3個以上の機能、可換・非可換の二次形式群、既存機能を使った新しい合成を同一最終目標で比較する。単純なコピーは比較対照に限定し、研究目的は非線形計算の再利用とする。

大きな幅を先に回すより、同一入力・同一品質・source込みの予算を固定し、再利用する機能数を増やしたときの追加取得費を測るのが次の主軸である。一般Nの時刻4二次full-rank構成、固定振幅での条件数保証、数値的有効次元の増加も未解決として残す。

## 13. 再現と保存範囲

Python3.12.16、requirements.txtの版を使用。完全ZIPは`arc/core.py`とこの研究ディレクトリを同じ相対配置で含む。研究コードから親の`arc.core`をimportする。

```bash
python -m pip install -r research/nonlinear_reuse/requirements.txt
python research/nonlinear_reuse/experiment.py all --workers 3
python research/nonlinear_reuse/verify.py
python research/nonlinear_reuse/diagnostics.py
python research/nonlinear_reuse/check_coefficients.py
python research/nonlinear_reuse/check_constructions.py
python research/nonlinear_reuse/summarize.py
python research/nonlinear_reuse/write_report.py
```

既存モデルJSONがある場合、学習はその区間を再利用する。完全な再学習はZIPの別コピーでmodels/とinitial/の該当結果を取り除いてから行う。既存原資料は変更・削除しない。浮動小数点計算・BLAS実装差や測定時間の完全一致は要求しない。検証用閾値はコード内に固定した。

GitHubは新規研究ディレクトリ内の報告、計画、コード、集計・診断CSV、環境、公開用整数証明書を扱う。全初期・最終・checkpoint重み、全データ、全NPZ証明書は別の完全ZIPに保存する。原資料や全重みがGitHubへ収録済みだとは主張しない。完全内容はSHA256SUMS.txtで検査できる。

## ERROR CHECK

- 中核coreのSHA256は`888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`で、3原ZIPと一致。変更していない。
- 解析の疎性・特徴座標を学生へ強制していない。診断介入を学習に使っていない。
- 一次、二次jet、純二次関数、独立係数、関数線形独立、数値有効次元を区別した。
- 係数次元の上限と、再利用による取得費低下は別の主張。有限体計算を浮動小数点rankと呼ばない。
- 事前学習費用、未達、後で合格を失う例、source未達、未知延長失敗を保存した。
- 全結果は同品質のTransformer比較ではない。パラメータ10分の1・演算10分の1・速度3倍を達成したとは主張しない。

次に考える問い：一度覚えた非線形中間計算の因果的な再利用を、単なる入力方向の選択や学習初期化の改善から、どの介入と新規機能群で切り分けるか。
''')
    report='\n'.join(pieces)
    if (ROOT/'linear_control'/'summary.csv').exists():
        control=list(csv.DictReader((ROOT/'linear_control'/'summary.csv').open()))
        control_rows=[]
        cn={'scratch_target':'初期値から','transfer_square':'平方source','transfer_linear':'線形source','transfer_unrelated':'別入力の平方source'}
        for mode in cn:
            c=next(x for x in control if x['mode']==mode)
            control_rows.append([cn[mode],f'{float(c["median_acquisition_updates"]):,.0f}',f'{float(c["min_acquisition_updates"]):,.0f}–{float(c["max_acquisition_updates"]):,.0f}',f'{float(c["median_source_inclusive_updates"]):,.0f}',f'{c["target_final_passes"]}/5',fmt(c['median_test_target_nmse']),fmt(c['min_test_target_nmse'])+'–'+fmt(c['max_test_target_nmse'])])
        extra=r'''### 6.5 入力方向の学習を切り分ける線形source追試

主研究の結果を見た後、別の計画を固定し、幅56・新データseed2026121701・新しい5seed2026121711–15で35区間を追加した。これは当初計画へ事後的に混ぜず、[linear_control/CONTROL_PLAN.md](linear_control/CONTROL_PLAN.md)と[追試報告](linear_control/README.md)に分離して保存した。主198区間と合わせて233区間、27組の初期値となる。

線形sourceは時刻2の0.5u。平方sourceと同じ入力成分を使うが、教師関数としての非線形合成を含まない。源学習1000、取得6000、optimizer・データ対応・評価条件は主研究と同じ。全3種類のsourceは5/5最終test合格した。

'''+table(control_rows,['事前学習条件','取得更新数中央値','範囲','源学習込み中央値','最終新機能合格','test NMSE中央値','test NMSE範囲'])+r'''
平方sourceは線形sourceより4/5対応seedで早く、中央値比0.25。事前の「20%以上短縮、4/5対応勝利、sourceとtargetの合格」規則をPASSした。関連する入力成分を使うだけの線形sourceでは、同じ短縮を再現できなかった。source費用込みでも平方source2,000対scratch4,000、線形source5,000だった。

ただし主確認ではsource込みscratchと同費用だったので、総費用の削減率は確認集団に依存する。さらに最終test NMSE中央値は線形source0.002814の方が平方source0.004169より小さい。初回到達速度と固定最終誤差は別の評価である。平方sourceの利点を万能の最適化優位としない。

線形sourceは50–93更新で合格した後も規定通り1000更新した。source間の偶奇性、曲率、源・標的の相関、過剰事前学習、内部条件数の差は残る。従ってこの追試のPASSも、平方を計算する特定の内部回路が因果的に再利用された証明ではない。target-only転移の旧source保持は各条件0/5だった。

35区間の実行経過26.580秒、61検証PASS。独立再評価1,274,880入力・checkpoint対、最大NMSE差4.44e-15。主研究と合わせて全233モデルの独立forward再評価は9,145,344入力・checkpoint対。ハードウェア・FP64・batch32・各BLAS1 thread・3 worker条件は共通で、実効クロックは未測定。

'''
        report=report.replace('## 7. 更新数・総演算量・実時間の分離',extra+'## 7. 更新数・総演算量・実時間の分離')
        report=report.replace('次は入力方向だけを先に学ぶ線形sourceを対照にし、その後、3個以上の機能、','線形source対照まで実行した。次は3個以上の機能、')
        report=report.replace('seed差、2個のデータ集合、単一課題族','seed差、主2個と追試1個のデータ集合、単一課題族')
        report=report.replace('主H2は確認N56 PASS、N14 FAIL。','主H2は確認N56 PASS、N14 FAIL。新データの線形source対照はPASS。')
    (ROOT/'README.md').write_text(report,encoding='utf-8')
    print('README.md written',sum(map(len,pieces)))

if __name__=='__main__':main()
