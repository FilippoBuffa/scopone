# Scopone Scientifico via RL: approccio e accortezze

Documento di progetto: come è costruito l'agente, quali scelte hanno
funzionato, e soprattutto le trappole scoperte lungo la strada (con la loro
soluzione), perché sono la parte facile da dimenticare e costosa da
riscoprire.

## 1. Il motore di gioco

- Carte come interi 0..39 (`suit*10 + rank-1`), insiemi di carte come
  bitmask a 40 bit (`cards.py`): mani, tavolo e prese sono `int`, le
  operazioni di gioco sono AND/OR — veloce e senza allocazioni.
- Stato immutabile (`state.py:GameState`), regole in `rules.py`: presa
  obbligatoria su match diretto di rank (prende TUTTE le carte di quel
  rank), altrimenti combinazioni a somma, altrimenti "banca". A fine mano le
  carte rimaste in tavola vanno all'ultima squadra che ha preso.
- Punteggio (`scoring.py`): carte, denari, settebello, primiera, scope.
- **L'episodio di RL è la singola mano** (~10 decisioni a giocatore), non la
  partita ai 21: orizzonte corto, credito più facile da assegnare.
  Trade-off consapevole: vicino ai 21 la strategia reale cambia (chiudere in
  sicurezza vs massimizzare) e questo agente non lo modella.

## 2. Architettura della rete (`rl/network.py`)

Actor-critic con **scoring azione-per-azione**: l'attore non ha una testa a
dimensione fissa con action-mask, ma combina l'embedding dello stato con
l'embedding di ciascuna azione candidata e produce un logit per azione. Lo
spazio di azioni a dimensione variabile (le mosse legali cambiano a ogni
turno) è gestito in modo naturale.

Il critico è **separato e centralizzato (CTDE)**: vede tutte e 4 le mani,
riordinate in relativo al giocatore di turno. Si usa solo in training (e
nella ricerca PIMC su mondi determinizzati, dove è legittimo) — mai per
scegliere l'azione in partita.

Dimensioni attuali: torso 256×3 strati, embedding azione/scorer 128
(~0,55M parametri). `load_checkpoint` **deduce l'architettura dalle forme
dei pesi**, quindi i checkpoint di qualunque generazione restano caricabili.

## 3. Feature esplicite (`rl/features.py`)

Filosofia: gli indizi che un giocatore esperto calcola a mente vengono
**calcolati esplicitamente e dati in input**, non lasciati "scoprire" alla
rete da sequenze grezze (troppo sample-inefficient a questa scala):

- one-hot di mano, tavolo, prese per squadra; storico "chi ha giocato cosa"
  per posto relativo;
- **scope rifiutate** per posto (`declined_scopa`): chi non ha chiuso una
  scopa disponibile probabilmente non ha quel rank;
- **copie non viste per rank** (`unseen_by_rank`): quante copie di ogni rank
  sono ancora nelle mani nascoste;
- **parità di spariglio** per rank (`spariglio_parity`): 1 se un numero
  dispari di copie è già stato catturato — il concetto attorno a cui ruota
  la teoria umana del finale di mano (i rank sparigliati determinano chi
  controlla le ultime prese);
- per ogni azione candidata: copie non viste del rank giocato e
  **vulnerabilità a scopa del tavolo risultante** — se la somma dei rank del
  tavolo che l'azione lascia è ≤ 10, quante carte nascoste possono spazzarlo
  (all'apertura coincide col rank giocato, a metà mano è molto più preciso).

Le feature nuove si aggiungono **in coda ai blocchi** (prima dei 3 scalari
finali per obs/stato, in fondo per le azioni): così i checkpoint vecchi si
adattano con un semplice padding di colonne a zero
(`evaluate._upgrade_legacy_state_dict`) e giocano identici a prima.

## 4. Training PPO self-play (`rl/train_dual.py`)

- **Reward denso potential-based**: ogni mossa riceve la variazione del
  "punteggio se la mano finisse ora" rispetto all'ultimo incasso della
  propria squadra. Telescopico: la somma coincide col punteggio reale
  (nessuna distorsione della policy ottima), ma il segnale arriva subito.
- **GAE(λ=0.95)**: le preferenze sottili (~0,3 punti tra due scarti)
  affogano nel rumore dei ritorni Montecarlo puri; λ=1 riproduce il
  comportamento storico (coperto da test di equivalenza).
- **Entropy decay lineare** (0.02 → 0.002): esplorazione piena all'inizio,
  policy affilata alla fine.
- **Anti co-adattamento**: per una frazione delle mani l'avversario è un
  checkpoint congelato dal pool storico oppure il **bot euristico** — che,
  a differenza del pool (reti anch'esse in training), punisce in modo
  costante e deterministico gli errori "ovvi" (es. scarti pericolosi).
- **Training duale su 2 GPU**: due reti indipendenti si allenano l'una
  contro l'altra dal vivo (un solo processo, un device ciascuna), ciascuna
  col proprio pool e le proprie traiettorie. Questione aperta e onesta: non
  è stato misurato se due reti battano una rete sola con batch doppio — una
  popolazione di 2 aggiunge poca diversità rispetto al pool storico; da
  verificare con un A/B o semplificare.
- **Self-play parallelo** (`rl/parallel_selfplay.py`): 24 worker CPU
  persistenti in stile DouZero, cache incrementale dei checkpoint del pool.
  Speedup ~8,6× (256 mani: 4,6s → 0,5s). Il collo di bottiglia era il loop
  Python sequenziale, non la GPU.

## 5. Le accortezze (trappole scoperte e soluzioni)

Questa è la sezione da rileggere prima di toccare qualsiasi cosa.

### 5.1 Bias di posizione (~34% vs 66% tra agenti IDENTICI)
Il giocatore 0 apre sempre su tavolo vuoto (lo scarto più pericoloso del
gioco) e la squadra 1 chiude la mano incassando le carte rimaste. Misurato:
due euristici identici → squadra 0 vince il 34%, −1,67 punti/mano. Ogni
valutazione a sedili fissi sottostima di 10-15 punti percentuali chi siede
in squadra 0 — per settimane "vs se stesso precedente" è sembrata una
regressione che non esisteva.

**Soluzioni**: in valutazione, ogni smazzata si gioca **due volte a sedili
invertiti** (stile duplicate bridge — elimina il bias E riduce la varianza,
la fortuna della smazzata si cancella in coppia); in training duale, quale
rete gioca quale squadra è **estratto a caso a ogni mano** (prima del fix,
la rete B non aveva letteralmente mai aperto una mano dal vivo: 18,8% di
aperture sbagliate contro il 9,0% della rete A).

### 5.2 Baseline su almeno 300 mani, con CI, contro più avversari
Su 100 mani il rumore è ~±7 punti percentuali: una baseline greedy misurata
al 61% si è rivelata essere 51% su 300 mani, ribaltando (in positivo) il
giudizio sulla ricerca PIMC. Mai trarre conclusioni da meno di 300 mani —
regola che questo stesso documento ha violato al primo giro (il 65% del
PIMC era su 60 mani). Strumenti: `EvalResult.win_rate_ci()` (Wilson 95%,
stampato da `summary()`) e `python -m scopone.rl.tournament` per il
round-robin multi-avversario. Vincere contro il solo euristico (che
sappiamo difettoso, §5.5) non è una misura di forza: serve il confronto
con ISMCTS e la prova exploiter.

### 5.3 Semantica del critico: residuo, non punteggio finale
Il critico è allenato sui ritorni del reward denso, quindi stima lo **swing
residuo** ((finale − potenziale corrente)/4), non il punteggio finale. Chi
lo usa come valutatore (es. PIMC modalità value) deve ricomporre:
`stima_finale = potenziale(s) + 4·critico(s)`. Senza questa correzione le
azioni che incassano subito vengono sistematicamente sottovalutate.

### 5.4 La ricerca senza prior può essere peggiore della policy
Con un valutatore debole (critico rumoroso, pochi mondi), la ricerca pura
sceglie peggio dell'attore nudo (misurato: 47% vs baseline 51%). Soluzione
stile PUCT: `score = valore_medio_mondi + prior_weight·log_softmax(logit)` —
si devia dal greedy solo con evidenza convincente.

### 5.5 L'euristico è un pessimo maestro di aperture
Il bot euristico apre con la carta più bassa ignorando le molteplicità:
61% di aperture da carta singola, **peggio del random** (39%). Ottimo come
sparring punitivo, da non usare mai per imitazione delle aperture.

### 5.6 Robustezza spicciola che ha morso davvero
- `ppo_update` con batch vuoto = no-op (con mitigazione alta un'intera
  iterazione può non produrre campioni per una rete: crashava su
  `np.stack([])`).
- Worker `spawn`, mai `fork` (CUDA inizializzato nel padre).
- Misurare i comportamenti con **probe mirati**, non a occhio dalle mani
  renderizzate: il probe delle aperture (500 smazzate) ha mostrato che la
  rete era passata da 33,6% a 9,0% di aperture sbagliate mentre "a occhio"
  sembrava non imparare (e il 9% residuo include trade-off difendibili,
  es. proteggere una coppia di 7 per la primiera).

## 6. Ricerca e expert iteration (`rl/pimc.py`, `rl/expert_iteration.py`)

Per lo Scopone la letteratura è netta: la forza vera sta nella ricerca
(Di Palma & Lanzi: ISMCTS batte tutte le strategie esperte codificate).

**PIMC**: al proprio turno si campionano N "mondi" (assegnazioni casuali
delle carte non viste, consistenti con TUTTA l'informazione pubblica:
dimensioni delle mani dallo storico, prese, ultima squadra a prendere);
ogni azione legale si valuta in ogni mondo (rollout greedy fino a fine mano,
oppure critico corretto col potenziale) e si media, col prior della policy.

Benchmark **preliminare** (checkpoint 128×2 del run PPO, vs euristico —
coppie duplicate, ma campioni piccoli e più variabili cambiate insieme:
indicativo, non conclusivo; il 65% su 60 mani ha CI95 ~±12 punti, cfr.
§5.2 applicata a noi stessi):

| agente | win rate | punti/mano |
|---|---|---|
| policy greedy (300 mani) | 51,0% | +0,91 |
| PIMC value+prior, 32 mondi (150 mani) | 55,3% | +1,25 |
| PIMC rollout+prior, 16 mondi (60 mani) | 65,0% | +1,95 |

Il verdetto serio spetta a `python -m scopone.rl.tournament`: round-robin
multi-avversario (incluso **ISMCTS**, la baseline pubblicata di Di Palma &
Lanzi, implementata in `rl/ismcts.py` senza rete), ≥300 coppie duplicate,
CI95 di Wilson su ogni cella, una variabile alla volta. Misura worst-case
complementare: `train.py --exploit <checkpoint>` allena una rete fresca il
cui unico compito è battere il bersaglio congelato — se lo demolisce, i
win rate medi del bersaglio sono cosmetici.

**Inferenza sui mondi** (debolezza nota n.1 del PIMC ingenuo, corretta):
i mondi non sono più uniformi — vengono ponderati per (a) le scope
rifiutate (chi ha rifiutato un rank difficilmente lo tiene in mano) e
(b) opzionalmente la log-verosimiglianza dell'intero storico sotto la
policy (si ricostruisce la smazzata implicata dal mondo, si rigioca lo
storico e si accumula la probabilità delle mosse altrui realmente
giocate — idea di DeltaDou/Suphx). Attivabile con `pimc-infer:` nel
torneo.

**Testa di belief** (opponent modeling, stile DouZero+/Suphx): la rete ha
una testa ausiliaria che, dall'osservazione, predice per ogni carta
nascosta quale posto relativo la tiene. Allenata in supervisione durante il
self-play con etichette gratis (il full state del critico contiene le mani
vere; `--belief-coef`, la loss parte da ln(3)≈1.099 e scende man mano che
la rete impara a inferire), attiva sia nel PPO che nella distillazione
ExIt. Doppio beneficio: (a) il PIMC può campionare mondi direttamente
calibrati (`pimc-belief:` nel torneo, `belief_sampling=True`), (b) come
loss ausiliaria spinge il torso a rappresentare l'inferenza sulle mani.
Attenzione: sui checkpoint allenati prima della testa (caricati con
`strict=False`) la testa è casuale — mai usare `pimc-belief:` con quelli.

**Expert iteration** (ExIt / AlphaZero-style): il PIMC gioca tutti e 4 i
posti, l'attore si distilla sui **target soft** della ricerca (softmax a
temperatura dei punteggi per azione — distillare l'argmax di un esperto a
pochi mondi insegnerebbe anche il suo rumore di campionamento), il critico
sugli esiti reali (MSE sul residuo di potenziale); la rete migliorata rende
migliore la ricerca del round successivo. **Gating stile AlphaZero**: la
rete di fine round sostituisce la migliore solo se non perde contro di lei
(`--gate-hands`), altrimenti il round viene scartato — senza gate l'ExIt
può degradare silenziosamente per round interi. Il verdetto value-vs-rollout
come maestro va rimisurato dopo i primi round (il critico distillato sugli
esiti della ricerca esce dalla distribuzione del solo PPO).

## 7. Pipeline completa

1. **PPO duale**: `python3.10 -m scopone.rl.train_dual --iterations 1000
   --hands-per-batch 1024`
2. **Scelta del campione**: `evaluate A --opponent B --hands 400`
3. **Expert iteration**: `python3.10 -m scopone.rl.expert_iteration --init
   <migliore> --mode rollout --worlds 16 --rounds 20 --hands-per-round 512
   --num-workers 28`
4. **Giocatore finale** = ricerca sopra la rete distillata:
   `pimc:<checkpoint>` (in `render`/`evaluate`).

## 8. Riferimenti

- Di Palma, Lanzi — *Traditional Wisdom and MCTS Face-to-Face in the Card
  Game Scopone*, IEEE ToG 2018 ([arXiv 1807.06813](https://arxiv.org/abs/1807.06813))
- Zha et al. — *DouZero: Mastering DouDizhu with Self-Play Deep RL*
  ([arXiv 2106.06135](https://arxiv.org/abs/2106.06135)) — attori paralleli
- Anthony et al. — *Thinking Fast and Slow with Deep Learning and Tree
  Search* (ExIt)
- *AlphaZe\*\** ([Frontiers in AI 2023](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2023.1014561/full)) — AlphaZero-like per informazione imperfetta
- Schulman et al. — PPO / GAE
