# Grasp miss — Roman Urdu

Source: `foresight_docs/DESIGN_V3.md` section 2 (adopted 2026-12-03).
Yeh report us hisaab ki zabaan hai. Jo tables neeche hain woh **model ki prediction** hain. Doc kehta hai inhen measurement se confirm karna baaki hai.

## Ek line

Haath kitna miss karega, yeh cheez ki raftaar pe nahi. Sirf is pe ke tumhari guess kitni galat hai, aur haath us ghalti ko kitni zor se theek karta hai.

```
e_ss = ε_p + δv / K
```

`ε_p` jagah ki guess ki ghalti hai. `δv` raftaar ki guess ki ghalti hai. `K` haath ka zor hai.

## Kaun kahan hai

Seedhi line. Teer cheez ki raftaar ki taraf hai.

```text
raftaar →

cheez o ---- offset d ---- perfect (o + d) ---- miss e ---- haath h
guess p̂ ---- offset d ---- nishaana h*
```

Perfect jagah asli cheez plus offset hai: `o + d`.
Nishaana guess plus wahi offset hai: `p̂ + d`.
Miss `e` haath aur perfect jagah ka farq hai.

```mermaid
flowchart LR
  o["asli cheez o"] --> perfect["perfect jagah o + d"]
  guess["guess p-hat"] --> target["nishaana h* = p-hat + d"]
  target --> hand["haath h"]
  perfect --> miss["miss e = h - (o + d)"]
  hand --> miss
```

## Harfe

| Harf | Matlab |
|---|---|
| `o` | cheez asli jagah |
| `p` | cheez ki jagah jab `t = 0` |
| `v` | cheez ki asli raftaar, seedhi aur steady |
| `t` | waqt |
| `p̂` | guess: cheez kahan hai |
| `v̂` | guess: cheez kitni tez hai |
| `τ` | woh waqt jis pe aim kar rahe ho. Har frame pe yeh "abhi" hota hai |
| `d` | offset. Plan kehta hai haath cheez se itna door baithe |
| `h*` | nishaana, jahan haath ko hona chahiye |
| `h` | haath abhi kahan hai |
| `ḣ` | haath ki speed |
| `K` | haath kitni zor se khaali jagah band karta hai. Bara `K` = jaldi react |
| `e` | miss: haath minus perfect jagah |
| `ε_p` | `p̂ − o`. Jagah ki guess kitni khisak hui hai |
| `δv` | `v̂ − v`. Raftaar ki guess kitni tez ya slow hai |
| `e_ss` | jab miss badalna band ho jaye, jo gap reh jaye |

## Teen lines

### 1. Cheez

```
o(t) = p + v·t
```

Cheez seedhi line mein, ek hi raftaar se chal rahi hai. Tez ya slow nahi ho rahi. `p` shuru ki jagah hai, `v` asli raftaar, `t` waqt.

### 2. Nishaana

```
h* = p̂(τ) + d
```

Jahan haath ko hona chahiye. Guess aur offset jor do. Har frame pe yeh nishaana **tazi guess** se dubara banta hai. Purani late guess ke peeche nahi bhagte.

### 3. Haath

```
ḣ = v̂ + K·(h* − h)
```

Haath ki speed do hisson ki hai.

1. `v̂` — cheez ki guessed raftaar, taake haath us ke sath chale.
2. `K·(h* − h)` — nishaane se jo doori bachi hai, usko zor se band karo.

## Miss

```
e = h − (o + d)
```

Perfect jagah `o + d` hai. Miss yeh hai ke haath us se kitna aage ya peeche hai.

## Miss kaise badalta hai

`d` is dauran fixed hai. Miss tabhi badalta hai jab haath ki speed aur cheez ki speed alag hon:

```
ė = ḣ − v
```

Haath ki speed andar daalo:

```
ḣ = v̂ + K·(h* − h)
h* = p̂ + d
```

```
ė = (v̂ − v) + K·(p̂ + d − h)
```

Haath ko miss ki zabaan mein likho: `h = e + o + d`. Offset kat jaata hai:

```
p̂ + d − h = (p̂ − o) − e
```

Is liye:

```
ė = (v̂ − v) + K·(p̂ − o) − K·e
```

Teen dhakke:

```mermaid
flowchart TB
  speed["v-hat - v : raftaar ki guess thori tez ya slow"] --> miss["miss ki tabdeeli ė"]
  pos["K · p-hat - o : jagah ki guess nishaane ko khiska deti hai"] --> miss
  pull["-K · e : haath miss ko wapas zero ki taraf kheenchta hai"] --> miss
```

Asli raftaar `v` sirf `v̂ − v` ke andar aati hai. `v̂` usko cancel kar deta hai. Cheez bhi chal rahi hai, haath bhi lagbhag utni hi raftaar se. Farq sirf guess aur sach ke beech rehta hai.

## Jab sab set ho jaye

`ė = 0` karo. `ε_p = p̂ − o` aur `δv = v̂ − v` likho:

```
0 = δv + K·ε_p − K·e_ss
e_ss = ε_p + δv / K
```

| Hissa | Kya karta hai |
|---|---|
| `ε_p` | Jagah ki galat guess seedhi miss mein chali jaati hai. Guess 5 mm right ho to aim bhi 5 mm right rehti hai. Yeh 5 mm sirf misal hai, design ka number nahi. |
| `δv / K` | Raftaar ki galat guess ek chhota gap chhorti hai. Haath aage ya peeche creep karta hai jab tak wapas kheenchna us extra speed ko cancel na kar de. `K` jitna sakht, gap utna chhota. |

Do misalen, dono **sirf samajhne ke liye**. In numbers ka design mein koi measurement nahi.

| ε_p | δv | K | e_ss |
|---|---|---|---|
| 0 | 0 | koi bhi | 0. Guess sahi ho to miss set hokar khatam |
| 4 mm | 1.3 cm/s = 13 mm/s | 10 /s | 4 + 13/10 = 5.3 mm |

Doosri line ka `1.3 cm/s` design ki 10-frame speed-spread hai (neeche table). `K = 10 /s` design mein likha nahi. Yeh sirf yeh dikhane ke liye hai ke `/ K` speed-error ko mm mein badal deta hai.

## Raftaar formula se kyun nikal jaati hai

Haath ko `v̂` diya gaya hai, is liye woh cheez ke sath chalta hai. Steady miss mein asli `v` akela nahi rehta. Rehti hai `δv`, yani guess kitni off hai.

```mermaid
flowchart LR
  object["cheez speed v"] --> cancel["farq v-hat - v"]
  feed["haath ko di hui speed v-hat"] --> cancel
  cancel --> left["jo rehta hai: δv / K"]
  poserr["jagah ki ghalti ε_p"] --> total["e_ss"]
  left --> total
```

Tez cheez apne aap miss nahi barhati. Miss tab barhta hai jab tracker ki raftaar galat ho, ya jagah ki guess khisak jaye.

## Delay formula mein kyun nahi

Har frame pe nishaana tazi `p̂` se dubara banta hai. Network delay `Δ` is steady-miss formula mein nahi aata.

Jo look-ahead ab bhi matter karti hai, woh hamesha itni hai:

```
1/30 + 0.18 = 0.21 s
```

`1/30` ek frame hai. `0.18 s` gripper band hone ka waqt hai. `Δ` chahe 0 ho ya 300 ms, yeh 0.21 s wahi rehta hai. Yeh design ka hisaab hai, measurement nahi.

Model prediction, 10 frames, `σ_p = 4 mm`, `w = 10 mm`. Doc kehta hai: measurement se confirm karna hai.

| Δ | har frame tazi state | state sirf plan ke waqt |
|---|---|---|
| 0 ms | 91.4% | 55.0% |
| 300 ms | 91.4% | 32.0% |

Tazi state wala column delay se nahi hilta. Purani state wala column 300 ms pe 55.0% se 32.0% gir jaata hai.

## Speed guess ko kitne frames chahiye

Least squares, jo is hisaab mein Cramér–Rao bound ke barabar hai. `σ_p = 4 mm`, frame gap `h = 1/30 s`.

| frames | σ_v |
|---|---|
| 2 | 17.0 cm/s |
| 10 | 1.3 cm/s |
| 15 | 0.7 cm/s |

`σ_v` yeh hai ke raftaar ki guess kitni phail sakti hai. Yeh `δv` ki koi ek trial ki value nahi. Zyada frames, patli spread.

Design yeh bhi kehta hai: frames se acceleration nikaalna usi frame count pe forecast ko **4–7 guna** bura kar deta hai. Is liye forecast seedha hai: `p̂(τ) = p + v·(τ − t)`. Acceleration sirf tab, jab scene pehle se pata ho, jaise gravity.

## Kaamyabi ka formula

Har axis pe miss ko Gaussian maana gaya hai:

```
P = erf( w / (σ_e · √2) )²
w = (80 mm − object width) / 2
```

`w` aadha khula faasla hai jisme haath phir bhi pakar sakta hai. 80 mm se cheez ki chaudai nikaal ke aadha karo. Square is liye hai ke dono axis ek sath andar hon. Upar wali 91.4% is formula ki model prediction hai, `w = 10 mm` ke sath. Yeh kisi trial ka score nahi.

## Yeh report kya sabit nahi karti

Yeh equations woh claim hain jo experiments ko confirm karna hai. Design ka claim yeh hai: 20 cm/s aur 300 ms pe kaamyabi, still cheez ke barabar ho, tracker ki accuracy aur haath ki reach ke andar. Woh claim tabhi maana jaye jab gate table commit ho aur har cell mein n ≥ 80 ho. Yeh file woh gate nahi hai.
