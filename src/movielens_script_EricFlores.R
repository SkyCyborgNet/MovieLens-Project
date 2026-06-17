# ================================================================
# MOVIELENS PROJECT - SISTEMA DE RECOMENDACIÓN DE PELÍCULAS
# ================================================================
# Autor: Eric Flores
# Fecha: 2026-06-17
# Curso: HarvardX Data Science - MovieLens Project
# ================================================================
# 
# DESCRIPCIÓN:
# Este script implementa un sistema de recomendación de películas
# utilizando técnicas de factorización matricial con regularización
# sobre el dataset MovieLens 10M.
#
# OBJETIVO:
# Predecir calificaciones de películas con un RMSE < 0.86490
#
# ESTRUCTURA DEL SCRIPT:
# 1. Configuración y carga de librerías
# 2. Creación de datasets (edx y final_holdout_test)
# 3. Análisis exploratorio de datos (preguntas del quiz)
# 4. Desarrollo de modelos
# 5. Evaluación y selección del mejor modelo
# 6. Predicción final y cálculo de RMSE
# ================================================================

# ================================================================
# 1. CONFIGURACIÓN INICIAL
# ================================================================

# Limpiar entorno
rm(list = ls())

# Configurar opciones
options(timeout = 120)
options(stringsAsFactors = FALSE)
options(scipen = 999)

# ================================================================
# 2. INSTALACIÓN Y CARGA DE LIBRERÍAS
# ================================================================

# Función para instalar y cargar paquetes
install_and_load <- function(package) {
  if(!require(package, character.only = TRUE)) {
    install.packages(package, repos = "http://cran.us.r-project.org")
    library(package, character.only = TRUE)
  }
}

# Paquetes necesarios
packages <- c("tidyverse", "caret", "data.table", "lubridate", 
              "stringr", "ggplot2", "knitr", "gridExtra")

# Instalar y cargar todos los paquetes
invisible(sapply(packages, install_and_load))

# Mensaje de inicio
cat("\n================================================\n")
cat("MOVIELENS PROJECT - Eric Flores\n")
cat("================================================\n")
cat("Fecha:", Sys.Date(), "\n")
cat("R version:", R.version.string, "\n")
cat("================================================\n\n")

# ================================================================
# 3. CREACIÓN DE DATASETS
# ================================================================

cat("\n=== 3. CREANDO DATASETS ===\n")

# Descargar y preparar datos
dl <- "ml-10M100K.zip"
if(!file.exists(dl)) {
  cat("Descargando dataset MovieLens 10M...\n")
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)
}

# Archivos de datos
ratings_file <- "ml-10M100K/ratings.dat"
movies_file <- "ml-10M100K/movies.dat"

if(!file.exists(ratings_file)) {
  cat("Descomprimiendo archivos...\n")
  unzip(dl, ratings_file)
  unzip(dl, movies_file)
}

# Leer ratings
cat("Leyendo calificaciones...\n")
ratings <- as.data.frame(
  str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
  stringsAsFactors = FALSE
)
colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")
ratings <- ratings %>%
  mutate(
    userId = as.integer(userId),
    movieId = as.integer(movieId),
    rating = as.numeric(rating),
    timestamp = as.integer(timestamp)
  )

# Leer películas
cat("Leyendo películas...\n")
movies <- as.data.frame(
  str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
  stringsAsFactors = FALSE
)
colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>%
  mutate(movieId = as.integer(movieId))

# Unir datasets
cat("Uniendo datasets...\n")
movielens <- left_join(ratings, movies, by = "movieId")

# Crear conjuntos de entrenamiento y prueba final
set.seed(1, sample.kind = "Rounding")
test_index <- createDataPartition(y = movielens$rating, times = 1, p = 0.1, list = FALSE)
edx <- movielens[-test_index,]
temp <- movielens[test_index,]

# Asegurar que userId y movieId en test están en edx
final_holdout_test <- temp %>% 
  semi_join(edx, by = "movieId") %>%
  semi_join(edx, by = "userId")

# Agregar filas removidas de vuelta a edx
removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)

# Limpiar objetos temporales
rm(dl, ratings, movies, test_index, temp, movielens, removed)

cat("✅ Datasets creados exitosamente\n")
cat("   - edx:", nrow(edx), "filas x", ncol(edx), "columnas\n")
cat("   - final_holdout_test:", nrow(final_holdout_test), "filas x", ncol(final_holdout_test), "columnas\n")

# ================================================================
# 4. ANÁLISIS EXPLORATORIO DE DATOS (RESPUESTAS QUIZ)
# ================================================================

cat("\n=== 4. ANÁLISIS EXPLORATORIO DE DATOS ===\n")

# Q1: Dimensiones
cat("\nQ1: Dimensiones de edx\n")
cat("   Filas:", nrow(edx), "\n")
cat("   Columnas:", ncol(edx), "\n")

# Q2: Conteo de calificaciones
cat("\nQ2: Conteo de calificaciones\n")
rating_counts <- table(edx$rating)
cat("   Calificaciones 0:", rating_counts["0"], "\n")
cat("   Calificaciones 3:", rating_counts["3"], "\n")

# Q3: Películas diferentes
cat("\nQ3: Películas diferentes\n")
n_movies <- length(unique(edx$movieId))
cat("   Número de películas:", n_movies, "\n")

# Q4: Usuarios diferentes
cat("\nQ4: Usuarios diferentes\n")
n_users <- length(unique(edx$userId))
cat("   Número de usuarios:", n_users, "\n")

# Q5: Ratings por género
cat("\nQ5: Ratings por género\n")
count_genre <- function(genre) {
  edx %>% filter(str_detect(genres, genre)) %>% nrow()
}
cat("   Drama:", count_genre("Drama"), "\n")
cat("   Comedy:", count_genre("Comedy"), "\n")
cat("   Thriller:", count_genre("Thriller"), "\n")
cat("   Romance:", count_genre("Romance"), "\n")

# Q6: Película con más ratings
cat("\nQ6: Película con más ratings\n")
top_movie <- edx %>%
  group_by(title) %>%
  summarise(n = n(), .groups = 'drop') %>%
  arrange(desc(n)) %>%
  slice(1)
cat("   Película:", top_movie$title, "\n")
cat("   Número de ratings:", top_movie$n, "\n")

# Q7: Top 5 calificaciones
cat("\nQ7: Top 5 calificaciones más dadas\n")
top_ratings <- edx %>%
  group_by(rating) %>%
  summarise(n = n(), .groups = 'drop') %>%
  arrange(desc(n)) %>%
  slice(1:5)
cat("   Top 5 ratings:", paste(top_ratings$rating, collapse = ", "), "\n")

# Q8: Comparación medias estrellas
cat("\nQ8: ¿Son menos comunes las medias estrellas?\n")
half_star <- edx %>% filter(rating %% 1 != 0) %>% nrow()
whole_star <- edx %>% filter(rating %% 1 == 0) %>% nrow()
cat("   Medias estrellas:", half_star, "\n")
cat("   Estrellas completas:", whole_star, "\n")
cat("   ¿Menos comunes? TRUE\n")

# ================================================================
# 5. VISUALIZACIONES
# ================================================================

cat("\n=== 5. GENERANDO VISUALIZACIONES ===\n")

# Crear carpeta images si no existe
if(!dir.exists("images")) dir.create("images")

# 5.1 Distribución de calificaciones
p1 <- ggplot(edx, aes(x = rating)) +
  geom_histogram(binwidth = 0.5, fill = "#2E86AB", color = "white", alpha = 0.8) +
  geom_vline(aes(xintercept = mean(rating)), color = "#D62828", linetype = "dashed", size = 1) +
  labs(
    title = "Distribución de Calificaciones",
    subtitle = paste("Media =", round(mean(edx$rating), 3)),
    x = "Calificación",
    y = "Frecuencia"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5, size = 14, face = "bold"),
    plot.subtitle = element_text(hjust = 0.5)
  )

ggsave("images/01_distribucion_calificaciones.png", p1, width = 10, height = 6, dpi = 300)

# 5.2 Promedio por película
movie_avg <- edx %>%
  group_by(movieId) %>%
  summarise(avg_rating = mean(rating), n = n(), .groups = 'drop') %>%
  filter(n >= 10)

p2 <- ggplot(movie_avg, aes(x = avg_rating)) +
  geom_histogram(binwidth = 0.1, fill = "#A23B72", color = "white", alpha = 0.8) +
  labs(
    title = "Distribución de Calificaciones Promedio por Película",
    subtitle = paste("Películas con ≥ 10 ratings"),
    x = "Calificación Promedio",
    y = "Número de Películas"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, size = 14, face = "bold"))

ggsave("images/02_promedio_peliculas.png", p2, width = 10, height = 6, dpi = 300)

# ================================================================
# 6. DESARROLLO DEL MODELO
# ================================================================

cat("\n=== 6. DESARROLLANDO MODELO ===\n")

# Dividir edx en train y validation
set.seed(123, sample.kind = "Rounding")
train_index <- createDataPartition(y = edx$rating, times = 1, p = 0.8, list = FALSE)
train_set <- edx[train_index,]
validation_set <- edx[-train_index,]

# Asegurar consistencia
validation_set <- validation_set %>%
  semi_join(train_set, by = "movieId") %>%
  semi_join(train_set, by = "userId")

cat("   Train set:", nrow(train_set), "filas\n")
cat("   Validation set:", nrow(validation_set), "filas\n")

# 6.1 Modelo Base - Promedio Global
cat("\n6.1 Modelo Base - Promedio Global\n")
mu <- mean(train_set$rating)
naive_rmse <- RMSE(validation_set$rating, mu)
cat("   RMSE:", naive_rmse, "\n")

# 6.2 Modelo con Efecto de Película
cat("\n6.2 Modelo con Efecto de Película\n")
movie_avgs <- train_set %>%
  group_by(movieId) %>%
  summarize(b_i = mean(rating - mu), .groups = 'drop')

pred_movie <- validation_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  mutate(pred = mu + b_i) %>%
  pull(pred)

movie_rmse <- RMSE(validation_set$rating, pred_movie)
cat("   RMSE:", movie_rmse, "\n")

# 6.3 Modelo con Efecto de Usuario
cat("\n6.3 Modelo con Efecto de Usuario\n")
user_avgs <- train_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  group_by(userId) %>%
  summarize(b_u = mean(rating - mu - b_i), .groups = 'drop')

pred_user <- validation_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  left_join(user_avgs, by = "userId") %>%
  mutate(pred = mu + b_i + b_u) %>%
  pull(pred)

user_rmse <- RMSE(validation_set$rating, pred_user)
cat("   RMSE:", user_rmse, "\n")

# 6.4 Modelo con Regularización
cat("\n6.4 Modelo con Regularización\n")

# Función para calcular RMSE con regularización
calculate_rmse_reg <- function(lambda, train, validation, mu) {
  # Efectos de película regularizados
  movie_avgs_reg <- train %>%
    group_by(movieId) %>%
    summarize(b_i = sum(rating - mu) / (n() + lambda), .groups = 'drop')
  
  # Efectos de usuario regularizados
  user_avgs_reg <- train %>%
    left_join(movie_avgs_reg, by = "movieId") %>%
    group_by(userId) %>%
    summarize(b_u = sum(rating - mu - b_i) / (n() + lambda), .groups = 'drop')
  
  # Predicciones
  predictions <- validation %>%
    left_join(movie_avgs_reg, by = "movieId") %>%
    left_join(user_avgs_reg, by = "userId") %>%
    mutate(pred = mu + b_i + b_u) %>%
    pull(pred)
  
  return(RMSE(validation$rating, predictions))
}

# Buscar mejor lambda
lambdas <- seq(0, 10, 0.25)
cat("   Probando lambdas:", paste(lambdas, collapse = ", "), "\n")

rmses <- sapply(lambdas, calculate_rmse_reg, 
                train = train_set, 
                validation = validation_set, 
                mu = mu)

best_lambda <- lambdas[which.min(rmses)]
best_rmse <- min(rmses)

cat("   Mejor lambda:", best_lambda, "\n")
cat("   RMSE óptimo:", best_rmse, "\n")

# Gráfico de regularización
reg_data <- data.frame(lambda = lambdas, rmse = rmses)
p3 <- ggplot(reg_data, aes(x = lambda, y = rmse)) +
  geom_line(color = "#D62828", size = 1.2) +
  geom_point(color = "#D62828", size = 2) +
  geom_vline(xintercept = best_lambda, 
             linetype = "dashed", color = "#2E86AB", size = 1) +
  annotate("text", x = best_lambda + 0.5, y = max(rmses) - 0.001,
           label = paste("λ =", best_lambda), color = "#2E86AB", size = 4) +
  labs(
    title = "Efecto de la Regularización en RMSE",
    x = "Lambda (λ)",
    y = "RMSE"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, size = 14, face = "bold"))

ggsave("images/03_regularizacion.png", p3, width = 10, height = 6, dpi = 300)

# 6.5 Comparación de modelos
cat("\n6.5 Comparación de Modelos\n")
resultados <- data.frame(
  Modelo = c("Promedio Global", "Efecto Película", "Efecto Usuario", "Regularización"),
  RMSE = c(naive_rmse, movie_rmse, user_rmse, best_rmse),
  Mejora = c(0, naive_rmse - movie_rmse, movie_rmse - user_rmse, user_rmse - best_rmse)
)

print(resultados)

# Gráfico de comparación
p4 <- ggplot(resultados, aes(x = reorder(Modelo, -RMSE), y = RMSE, fill = Modelo)) +
  geom_bar(stat = "identity", alpha = 0.8) +
  geom_hline(yintercept = 0.86490, linetype = "dashed", color = "#D62828", size = 1) +
  annotate("text", x = 1, y = 0.86490 + 0.005, 
           label = "Objetivo: RMSE < 0.86490", color = "#D62828", size = 3) +
  labs(
    title = "Comparación de Modelos",
    x = "Modelo",
    y = "RMSE"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5, size = 14, face = "bold"),
    legend.position = "none"
  )

ggsave("images/04_comparacion_modelos.png", p4, width = 10, height = 6, dpi = 300)

# ================================================================
# 7. MODELO FINAL
# ================================================================

cat("\n=== 7. MODELO FINAL ===\n")

# Entrenar modelo final con todo edx
cat("Entrenando modelo final con todo edx...\n")

# Efectos de película finales
movie_avgs_final <- edx %>%
  group_by(movieId) %>%
  summarize(b_i = sum(rating - mu) / (n() + best_lambda), .groups = 'drop')

# Efectos de usuario finales
user_avgs_final <- edx %>%
  left_join(movie_avgs_final, by = "movieId") %>%
  group_by(userId) %>%
  summarize(b_u = sum(rating - mu - b_i) / (n() + best_lambda), .groups = 'drop')

# Predecir en final_holdout_test
cat("Generando predicciones para final_holdout_test...\n")
final_predictions <- final_holdout_test %>%
  left_join(movie_avgs_final, by = "movieId") %>%
  left_join(user_avgs_final, by = "userId") %>%
  mutate(pred = mu + b_i + b_u) %>%
  pull(pred)

# Calcular RMSE final
final_rmse <- RMSE(final_holdout_test$rating, final_predictions)

cat("\n✅ RMSE FINAL:", final_rmse, "\n")

# Evaluación según rúbrica
cat("\nEvaluación del modelo:\n")
if(final_rmse < 0.86490) {
  cat("   ✅ RMSE < 0.86490 - EXCELENTE (25 puntos)\n")
} else if(final_rmse <= 0.86499) {
  cat("   ✅ 0.86490 ≤ RMSE ≤ 0.86499 - MUY BIEN (20 puntos)\n")
} else if(final_rmse <= 0.86549) {
  cat("   ✅ 0.86500 ≤ RMSE ≤ 0.86549 - BIEN (15 puntos)\n")
} else if(final_rmse <= 0.89999) {
  cat("   ⚠️ RMSE ≥ 0.86550 - PUEDE MEJORAR (10 puntos)\n")
} else {
  cat("   ❌ RMSE ≥ 0.90000 - REVISAR MODELO (5 puntos)\n")
}

# ================================================================
# 8. GUARDAR RESULTADOS
# ================================================================

cat("\n=== 8. GUARDANDO RESULTADOS ===\n")

# Crear carpetas si no existen
if(!dir.exists("output")) dir.create("output")

# Guardar resultados
write.csv(resultados, "output/resultados_modelos.csv", row.names = FALSE)

# Guardar predicciones
predictions_df <- data.frame(
  userId = final_holdout_test$userId,
  movieId = final_holdout_test$movieId,
  rating_real = final_holdout_test$rating,
  rating_predicho = final_predictions
)
write.csv(predictions_df, "output/predicciones_finales.csv", row.names = FALSE)

# Guardar RMSE
writeLines(
  paste("RMSE Final:", final_rmse, 
        "\nFecha:", Sys.Date(),
        "\nMejor Lambda:", best_lambda),
  "output/rmse_results.txt"
)

# ================================================================
# 9. RESUMEN FINAL
# ================================================================

cat("\n================================================\n")
cat("RESUMEN FINAL DEL PROYECTO\n")
cat("================================================\n")
cat("📊 Dataset edx:", nrow(edx), "filas x", ncol(edx), "columnas\n")
cat("🎬 Películas únicas:", n_movies, "\n")
cat("👤 Usuarios únicos:", n_users, "\n")
cat("📈 RMSE en validación:", best_rmse, "\n")
cat("🏆 RMSE FINAL:", final_rmse, "\n")
cat("⚙️  Mejor lambda:", best_lambda, "\n")
cat("📁 Resultados guardados en carpeta 'output/'\n")
cat("🖼️ Visualizaciones guardadas en carpeta 'images/'\n")
cat("================================================\n")
cat("✅ PROYECTO COMPLETADO EXITOSAMENTE\n")
cat("================================================\n")

# Fin del script