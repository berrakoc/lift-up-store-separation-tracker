# Data Contract

Bu belge, projedeki bütün modüllerin ve dışarıya verilen veri paketlerinin ortak dilidir. Bir sayı ancak hangi frame'de, hangi birimde ve hangi rotation sırasıyla verildiği bilinirse anlam taşır. Kodda bu tanımların karşılığı `sst/geometry.py`'dir.

## 1. Birimler

| Büyüklük | Birim |
|---|---|
| Uzunluk | mm |
| Açı | derece (fonksiyonların içinde radyan) |
| Zaman | s, release anı t = 0 |
| Pixel | px. Origin sol üst pixel'in **merkezi**, u sağa, v aşağı (OpenCV convention) |

Blender içeride metre kullanır. mm ↔ m dönüşümü yalnızca Blender script'lerinin giriş ve çıkışında yapılır.

## 2. Coordinate frame'ler

Üç frame de right-handed'dır (x × y = z).

| Kısaltma | Frame | Origin | x | y | z |
|---|---|---|---|---|---|
| **B** | Body | Store'un center of gravity'si (CG). Store ile birlikte hareket eder | buruna doğru | sağa | aşağı |
| **P** | Platform | Store'un release öncesi CG konumu. Uçağa sabittir | ileri | sağ kanada doğru | aşağı |
| **C** | Camera | Kameranın optical center'ı | görüntüde sağa | görüntüde aşağı | optical axis boyunca, kameranın baktığı yöne |

- t = 0 anında B ile P çakışır.
- Kamera uçağa bağlı olduğu için ölçülen hareket store'un **uçağa göre relative** hareketidir.

Yalnızca Blender tarafında kullanılan iki frame daha vardır. Dönüşümleri `sst/camera.py`'dedir:

| Kısaltma | Frame | Tanım | P ile ilişkisi |
|---|---|---|---|
| **W** | Blender world | Origin P ile aynı. x ileri, y **sol** kanat, z **yukarı**. Birim **metre** | `R_WP = Rx(180°)`: x aynı, y ve z işaret değiştirir |
| **Cb** | Blender camera | x görüntüde sağa, y görüntüde **yukarı**, kamera kendi **−z**'sine bakar | `R_CbC = diag(1, −1, −1)`: OpenCV camera frame'inden (C) |

Blender'a verilen her `matrix_world` bu iki dönüşümden geçer. Store için `matrix_world = T_WP · T_PB`, kamera için `matrix_world = T_WP · T_PC · diag(1, −1, −1, 1)`. Translation'lar mm'den metreye çevrilir. `blender/build_scene.py` her çalıştırmada kendi `project()` fonksiyonumuzu Blender'ın `world_to_camera_view` sonucuyla karşılaştırır (fark ≈ 1e-4 px).

### 2.1 Store modeli: model frame (M) → body frame (B)

Kaynak: `kaynaklar/eglin_store_full_scale_mm.step`.

| | Değer | Kaynak / kontrol |
|---|---|---|
| Model frame M | Origin **burun ucu**, x **kuyruğa**, birim mm | FreeCAD'de incelendi, Placement identity |
| Çap D, boy L | 508,1 mm; 5,941·D = 3018,6 mm | Bounding box x: 0 … 3018,62 |
| Fin'ler | 4 adet, **X configuration** (y ve z eksenlerinin arasında, 45°'de), fin tip'leri ±343,05 mm | Bounding box y, z |
| **CG** | Burundan **1417,3 mm** geride: `CG_M = (1417,3; 0; 0)` | DTIC raporu Tablo 2 (XCG = 4,65 ft) |

**Uyarı:** FreeCAD'in `CenterOfMass` değeri (x = 1664,8 mm) **kullanılmaz**. Bu değer uniform density varsayan bir centroid'dir, yani store'un her yerinin aynı yoğunlukta olduğunu kabul eder. Gerçek store'da kütle öne toplanır; fark bu yüzden 247 mm'dir.

**Transformation:**

```
p_B = Rz(180°) · (p_M − CG_M)      →      x_B = 1417,3 − x_M,   y_B = −y_M,   z_B = z_M
```

Yalnızca x'in işaretini çevirmek bir reflection olurdu (det = −1). Rz(180°) ise proper rotation'dır (det = +1). Bu transformation'da modelin +z yönü body frame'in +z'si, yani **aşağı** olur. FreeCAD'in front view'unda yukarı bakan yüz, uçağa asılı store'da aşağı bakar. Store ve fin'ler simetrik olduğu için bunun fiziksel bir sonucu yoktur. Yalnızca marker yerleşimini tarif ederken önem kazanır.

**Mesh:** `assets/eglin_body_mm.obj` **B frame'de ve mm cinsindendir**: origin CG'de, burun +x'te (x_B: −1601,32 … +1417,30). `freecad/prepare_model.py` ile üretilir, `tests/test_model.py` ile doğrulanır. Tessellation linear deflection'ı en fazla 0,1 mm, volume farkı %0,03'tür. Düz silindir bölgesinin içinde mesh vertex'i yoktur. Bu yüzden marker corner'larının 3D koordinatları mesh'ten değil, analitik silindirden (R = 254,05 mm) hesaplanır.

## 3. Pose tanımı

Raporlanan 6DoF değeri **B'nin P'ye göre pose'udur**:

```
p_P = R_PB · p_B + t_PB
```

- **X, Y, Z** = `t_PB`: CG'nin release anındaki yerinden displacement'ı (mm). Z pozitifse store aşağı inmiştir.
- **roll, pitch, yaw** = `R_PB`'nin Euler angle'ları (derece).
- `R_PB`'nin sütunları, body frame'in x, y ve z eksenlerinin platform frame'indeki yönleridir.

4×4 homogeneous transformation gösteriminde `T_AB`, B'deki bir noktayı A'ya taşır. Zincirde indisler ortada birbirini götürür:

```
T_PB = T_PC · T_CB      (T_CB: PnP'nin sonucu, T_PC: kameranın uçağa göre sabit extrinsic'i)
```

## 4. Euler angle'lar

**Sıra ZYX:** `R_PB = Rz(yaw) · Ry(pitch) · Rx(roll)`. Önce yaw, sonra dönmüş y ekseni etrafında pitch, en son iki kez dönmüş x ekseni etrafında roll uygulanır (intrinsic rotation). Sıra değişirse sonuç da değişir: "yaw 90°, sonra pitch 90°" burnu yukarı çevirir, "pitch 90°, sonra yaw 90°" burnu sağa çevirir.

| Açı | Eksen | Pozitif yön | Aralık |
|---|---|---|---|
| roll φ | body x | sağ kanat aşağı | [−180°, 180°) |
| pitch θ | y | burun yukarı | [−90°, 90°] |
| yaw ψ | z | burun sağa | [−180°, 180°) |

- **Açı farkı** (error hesabı dahil) her zaman `wrap_deg` ile alınır: 179° ile −179° arasındaki fark 2°'dir, 358° değil.
- **Gimbal lock:** pitch = ±90° olduğunda roll ile yaw birbirinden ayrılamaz, yalnızca farkları belirlidir. Bu yüzden veri paketlerinde Euler angle'ların yanında rotation matrix ya da quaternion da saklanacaktır (bkz. bölüm 5).

## 5. Veri dosyaları

### 5.1 `camera.json` (`blender/build_scene.py` üretir)

| Alan | İçerik |
|---|---|
| `width`, `height` | Render resolution (px) |
| `K` | 3×3 intrinsic matrix, **OpenCV convention**: `fx = fy = lens · W / sensor_width`, `cx = W/2 − 0,5`, `cy = H/2 − 0,5` (pixel (0,0) sol üst pixel'in merkezi) |
| `dist` | Lens distortion katsayıları `[k1, k2, p1, p2, k3]`. Synthetic'te hepsi 0 |
| `T_PC_mm` | 4×4: OpenCV camera frame'inden (C) platform frame'ine (P), mm. Sütunlar: x_C, y_C, z_C, kamera konumu |
| `fov_deg` | Yatay ve dikey field of view |
| `blender` | Kaynak ayarlar: `lens_mm`, `sensor_width_mm`, `sensor_fit` (her zaman HORIZONTAL) |

Bir noktanın pixel'i: `p_C = R_PCᵀ (p_P − t_PC)`, `[u, v, 1]ᵀ ∝ K · p_C` (`sst.camera.project`).

### 5.2 `markers_3d.json` (`blender/build_scene.py` üretir, layout: `configs/markers.toml`)

| Alan | İçerik |
|---|---|
| `frame` | Her zaman B (body frame), mm |
| `family`, `tag_size_mm` | `tag36h11`. Tag size = **siyah karenin kenarı** (8 hücre). Detector'ın bulduğu 4 corner bu karenin köşeleridir |
| `corner_order` | OpenCV aruco ile aynı: top-left, top-right, bottom-right, bottom-left |
| `tags[]` | `id`, tag merkezinin `x_mm` ve `phi_deg` değerleri, `corners_mm` (4×3) |

**Silindir üzerindeki konum:** Çevresel açı φ, body x ekseni etrafında +y'den +z'ye doğru ölçülür (right-hand rule). φ = 0° sağ, 90° alt, 180° sol, 270° üst. Yüzey noktası `(x, R cos φ, R sin φ)`, burada R = 254,05 + 0,1 mm (patch gövdenin 0,1 mm dışında).

**Tag'in kendi eksenleri:** right = +x_B (buruna doğru), down = artan φ yönündeki teğet. Böylece `right × down = −n` olur ve dışarıdan bakan kamera tag'i ayna görüntüsü olarak görmez. Tag kâğıt gibi sarılır: eksen boyunca kenar 120 mm, çevre boyunca yay uzunluğu 120 mm. 4 corner aynı düzlemdedir (eksene paralel iki doğru üzerinde). Eksene dik kenarlar ise yaydır. Corner'lar mesh'ten değil, silindir denkleminden hesaplanır (`sst/markers.py`).

### 5.3 `ground_truth.csv` (`sst.trajectory.write_ground_truth_csv`, `blender/render.py` yazar)

Her satır bir frame. **Frame 1 = t = 0** (release anı). Görüntü dosyası `frames/{frame:04d}.png`. Pose, B'nin P'ye göre pose'udur (bölüm 3).

| Sütun grubu | Sütunlar | Birim |
|---|---|---|
| Zaman | `frame`, `t_s` | –, s |
| Pose | `X_mm, Y_mm, Z_mm, roll_deg, pitch_deg, yaw_deg` | mm, ° |
| Velocity | `vX_mm_s, vY_mm_s, vZ_mm_s` ve Euler rate'leri `droll_deg_s, dpitch_deg_s, dyaw_deg_s` | mm/s, °/s |
| Acceleration | `aX_mm_s2, aY_mm_s2, aZ_mm_s2` ve `ddroll_deg_s2, ddpitch_deg_s2, ddyaw_deg_s2` | mm/s², °/s² |
| Body angular velocity | `p_deg_s, q_deg_s, r_deg_s` ve türevleri `dp_deg_s2, dq_deg_s2, dr_deg_s2` | °/s, °/s² |
| Orientation | `qw, qx, qy, qz` (unit quaternion, w ≥ 0, R_PB'nin karşılığı) | – |

**Eglin deney verisinden türetilmiş trajectory (`configs/trajectory_eglin.toml`):** PID94 Figure 7–8'deki rüzgâr tüneli noktaları (`configs/eglin_pid94_exp.csv`) makaledeki işaretlerle **olduğu gibi** P frame'e alındı: x geri hareket negatif, z aşağı pozitif, pitch-up pozitif. Makalede store "inward" (içe) hareket ediyor ve Y negatif. Bizim frame'imizde bunun anlamı store'un **sağ** kanat altında olduğudur (içe = −y). Makale metni "negative yaw" derken grafik pozitif değerler gösteriyor. İşaret convention'ı henüz doğrulanmadı. Ölçüm ~0,33 s'de biter. 0,33–0,5 s fonksiyonun devamıdır, ölçüm değildir.

**Euler rate ile body rate aynı şey değildir.** ZYX sırasıyla `p = φ̇ − ψ̇ sθ`, `q = θ̇ cφ + ψ̇ cθ sφ`, `r = −θ̇ sφ + ψ̇ cθ cφ`. Hepsi analitik formüllerden hesaplanır, türev alınmaz (`sst/trajectory.py`). Formüller `tests/test_trajectory.py`'de numerical türevle ve `Rᵀ·Ṙ` ile ayrıca doğrulanır.

### 5.4 `consistency.csv` (`python -m sst.consistency <scenario_dir>`)

`frame, t_s, n_detected, n_facing, n_false_id, n_outlier, mean_err_px, max_err_px`. `n_detected` yalnızca doğru eşleşen tag'leri sayar. `n_false_id` layout'ta olmayan ID'lerdir. `n_outlier` layout'ta olan ama corner farkı 5 px'i aşan, yani büyük ihtimalle yanlış okunmuş tag'lerdir. Hata istatistiklerine yalnızca doğru eşleşmeler girer.

### 5.5 `detections.csv` (`python -m sst.detect <scenario_dir>`)

`frame, marker_id, point_id, u_px, v_px`. Her satır bir 2D noktadır. `(marker_id, point_id)` çifti `markers_3d.json`'daki 3D noktayı belirler: AprilTag'de point_id 0 TL, 1 TR, 2 BR, 3 BL (`corners_mm` sırası). **Format marker türünden bağımsızdır** (merkez noktalı bir marker yalnızca point_id 0 yazar). Hiç marker bulunamayan frame'in satırı yoktur. Layout'ta olmayan ID'ler ve aynı frame'de iki kez okunan ID'ler dosyaya girmez. Ground truth kullanılmadan üretilir: yanlış okunmuş ama layout'ta var olan bir ID dosyada **kalabilir** (PnP'de RANSAC ayıklar).

Gri görüntü, renkli okunan frame'den `cv2.cvtColor` ile üretilir (`cv2.IMREAD_GRAYSCALE` farklı pixel değerleri verir).

### 5.6 `detection_eval.csv` (yalnızca ground truth varken)

`frame, t_s, n_visible, n_visible_found, n_correct, n_wrong, missed_ids, mean_err_px, max_err_px`. **visible:** görüş açısı < 60° ve dört corner'ı görüntü içinde. **correct / wrong:** bütün corner farkları ≤ 5 px / > 5 px. **detection rate** = Σ`n_visible_found` / Σ`n_visible`. `missed_ids`: visible olup doğru bulunamayanlar (boşlukla ayrılmış). Corner error yalnızca correct marker'lardan hesaplanır. Tanımlar `sst/detect/evaluate.py`'de.

### 5.7 `pose_estimates.csv` (`python -m sst.pose <scenario_dir>`)

`frame, status, X_mm, Y_mm, Z_mm, roll_deg, pitch_deg, yaw_deg, qw, qx, qy, qz, n_markers, n_points, n_inliers, reproj_rms_px`. Pose, B'nin P'ye göre pose'udur (bölüm 3). Her frame bağımsız çözülür, filtre yoktur, ground truth kullanılmaz.

| `status` | Anlamı |
|---|---|
| `ok` | Pose üretildi |
| `too_few_points` | 4'ten az nokta |
| `single_marker` | Pose'u destekleyen marker sayısı 2'den az (destek: noktalarının yarısından fazlası inlier) |
| `pnp_failed` | RANSAC ya da çözücü sonuç vermedi |
| `high_reprojection` | Inlier reprojection RMS > 3 px |

`ok` olmayan satırlarda pose sütunları **boştur** (uydurma ya da önceki değer yazılmaz). Parametreler (`sst/pose.py`, sonuçlara bakılarak ayarlanmadı): RANSAC eşiği 3 px, minimal çözücü AP3P, sonra SQPnP + Levenberg-Marquardt.

**En az 2 marker kuralı (planar pose ambiguity):** tek marker (4 coplanar, küçük alana yayılmış nokta) ile iki farklı pose pixel'leri noise düzeyinde aynı iyilikte açıklar (ölçülen: roll error 90°'ye, Y error 54 cm'ye kadar, reprojection < 0,25 px). Bu yüzden pose yalnızca en az 2 marker destekliyorsa üretilir. 2 marker aynı düzlemde olabilir ve ölçüm yine zayıftır.

### 5.8 `pose_errors.csv`, `pose_metrics.json` (`python -m sst.pose_eval <scenario_dir>`, yalnızca ground truth varken)

Error = estimate − ground truth (açılarda `wrap_deg`). `pose_metrics.json`: ideal noktalarla consistency kontrolü, t = 0'dan itibaren kesintisiz pose süresi, 0–0,5 s ve tüm dizi için pose oranı ile eksen bazında RMSE, %95, max |error|, bias.

### 5.9 `session.json` (arayüz oturumu, `sst/session.py`)

`source` (görüntü klasörü ya da video), `camera`, `markers`, `reference` (boş olabilir), `output`, `capture_fps`. Görüntü klasörü kullanıldığında `frames_dir` alanı da vardır: frame'ler kopyalanmaz, `sst/frames.py` oradan okur. Frame numarası: bütün dosya adları sayıysa o sayı, değilse doğal sıralamadaki yer (1'den); videoda k. kare = frame k.

