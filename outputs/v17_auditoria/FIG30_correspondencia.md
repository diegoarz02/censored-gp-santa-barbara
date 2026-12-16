# FIG30: correspondencia entre el diagrama de placas y el modelo

Cada nodo de `FIG30_plate_diagram_es.pdf` sale de `build_censored_gp` en `notebooks/_src/sbmodel.py` (lineas citadas). Especificacion dibujada: la principal del cadmio, con L = LD fijo (`limit_as_parameter=False`), anisotropica, con composites y estrato de fondo.

| Nodo | Distribucion o formula | Codigo |
|---|---|---|
| sigma_tot | HalfNormal(0.7) | sbmodel.py:165  sigma_tot = pm.HalfNormal('sigma_tot', sigma=sd_sigma)  (SD_SIGMA = 0.7) |
| rho | Beta(2, 2) | sbmodel.py:166  rho = pm.Beta('rho', alpha=2, beta=2) |
| sigma_f | sigma_tot * rho^(1/2) | sbmodel.py:167  eta = pm.Deterministic('eta', sigma_tot*sqrt(rho)); en el codigo se llama `eta`, en el texto sigma_f |
| sigma_n | sigma_tot * (1-rho)^(1/2) | sbmodel.py:168  sigma_n = pm.Deterministic('sigma_n', sigma_tot*sqrt(1-rho)) |
| s | coordenadas (dato) | argumento `xy` de build_censored_gp (UTM, n x 2); entra en el nucleo del GP |
| ell | InvGamma (2 ejes) | sbmodel.py:143  ell = pm.InverseGamma('ell', alpha, beta, shape=2)  (anisotropico, ARD; alpha y beta de ell_prior_params, sbmodel.py:44) |
| f | GP Matern 5/2 | sbmodel.py:170-180  cov_func = eta**2 * Matern52(2, ls=ell); gp = pm.gp.Latent(cov_func); f = gp.prior('f', X=xy). Vector de n componentes CORRELACIONADAS (no independientes): por eso se dibuja fuera de la placa |
| beta0 | N(ybar, 0.7^2) | sbmodel.py:134  beta0 = pm.Normal('beta0', mu=y_bar, sigma=sd_beta0)  (SD_BETA0 = 0.7; y_bar = media de log-detecciones) |
| beta | N(0, 0.5^2) | sbmodel.py:135  beta = pm.Normal('beta', 0, sd_beta, shape=k)  (SD_BETA = 0.5; k covariables estandarizadas) |
| b_bg | N(0, 0.5^2) | sbmodel.py:138  b_bg = pm.Normal('b_background', 0, sd_beta)  (desplazamiento de las muestras de fondo) |
| log_tau | N(0, 0.5^2) | sbmodel.py:187  log_tau = pm.Normal('log_tau', 0, 0.5)  (solo si hay muestras compuestas) |
| x_i | covariables (dato) | argumento `cov` (elev_oefa, slope_deg, log_dist_dump, log_dist_city, estandarizadas) |
| z_i | fondo (dato) | argumento `is_background` (indicador de estrato de fondo) |
| m_i | compuesta (dato) | argumento `is_composite` (indicador de muestra compuesta) |
| mu_i | beta0 + x_i' beta + b_bg z_i + f_i | sbmodel.py:136-139 y 181  mean_terms = beta0 + cov@beta + b_bg*is_background;  mu = pm.Deterministic('mu', mean_terms + f). En el texto de la v16 este predictor se llama eta(s) |
| sigma_i | sigma_n * exp(log_tau * m_i) | sbmodel.py:188  sd_i = sigma_n * exp(log_tau * is_composite)  (ec. sigmai del texto); sin compuestas: sd_i = sigma_n (190) |
| y_star | log-concentracion latente | sbmodel.py:193  dist = pm.Normal.dist(mu=mu, sigma=sd_i): no es una variable aleatoria del modelo, es la distribucion sobre la que se evaluan los dos terminos de la verosimilitud |
| v_i | dato observado | y_value (concentracion reportada) y `censored` (indicador); resolucion `resolution` = delta |
| LD, delta | constantes | `lod` (limite de deteccion, FIJO: log_limit = log(lod), sbmodel.py:222) y `resolution`; no hay razon libre en la especificacion principal (limit_as_parameter=False) |

## Diferencias respecto al diagrama anterior (c2_plate_diagram.py y FIG30 de la v16)

1. Se dibuja **LD** (limite de deteccion), no LOD, y se trata como constante conocida; la razon libre `r` y `L = LD*r` solo existen en la variante de sensibilidad (`limit_as_parameter=True`), que el diagrama no dibuja.
2. Las **n = 114** ubicaciones llevan el indice **i** (antes N y s).
3. Los nodos **log tau** y **m_i** aparecen y apuntan a la desviacion de y: sd_i = sigma_n exp(log tau m_i) (antes se omitian).
4. **beta0** aparece junto a **beta** (antes beta0 iba dentro de un vector beta sin prior propio).
5. **sigma_n** y **sigma_f** se dibujan como nodos deterministas de (sigma_tot, rho), como en el codigo (antes sigma_n era una raiz).
6. El campo **f** es un vector correlacionado de n componentes (GP), no n variables independientes: se dibuja fuera de la placa, con padres sigma_f, ell y las coordenadas s.
7. El predictor lineal se llama **mu_i** en el codigo y **eta(s)** en el texto de la v16; en el codigo `eta` es sigma_f (`sbmodel.py:167`). El texto y el diagrama usan sigma_f para el desvio del campo.
8. La verosimilitud (dos terminos): detectado -> `logdiffexp(logcdf(hi), logcdf(lo))` con lo, hi = log(v -/+ delta/2) (`sbmodel.py:206-210`); censurado -> `logcdf(log LD)` (`sbmodel.py:223`).
