import os
import torch 
import random
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torch.utils.data import random_split
from torch.utils.data import DataLoader, TensorDataset

from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics.pairwise import cosine_similarity

import itertools
import math
import scipy.stats as stats
from scipy.stats import kruskal

# -------------------------------------------------------------------------
# GLOBAL COLORS FOR CLUSTERS
# -------------------------------------------------------------------------
CLUSTER_COLORS_HEX = {
    0: "#1f77b4",  # blue
    1: "#d62728",  # red
    2: "#2ca02c",  # green
    3: "#ff7f0e",  # orange
    4: "#9467bd",  # purple
    5: "#8c564b",  # brown
    6: "#e377c2",  # pink
    7: "#7f7f7f",  # gray
    8: "#bcbd22",  # olive yellow
    9: "#17becf",  # cyan
}

CLUSTER_COLORS_RGBA = {
    0: "rgba(31,119,180,0.5)",   # #1f77b4
    1: "rgba(214,39,40,0.5)",    # #d62728
    2: "rgba(44,160,44,0.5)",    # #2ca02c
    3: "rgba(255,127,14,0.5)",   # #ff7f0e
    4: "rgba(148,103,189,0.5)",  # #9467bd
    5: "rgba(140,86,75,0.5)",    # #8c564b
    6: "rgba(227,119,194,0.5)",  # #e377c2
    7: "rgba(127,127,127,0.5)",  # #7f7f7f
    8: "rgba(188,189,34,0.5)",   # #bcbd22
    9: "rgba(23,190,207,0.5)",   # #17becf
}

def visualization_emb(kmeans, embeddings, name_method='PCA', save_fig_dir=None):
    """
    t-SNE + scatter plot of KMeans clusters.
    """
    graf = TSNE(n_components=2, random_state=42).fit_transform(embeddings)
    df_vis = pd.DataFrame(graf, columns=['Dim 1', 'Dim 2'])
    df_vis['Group'] = kmeans.labels_

    plt.figure(figsize=(12, 9))
    sns.scatterplot(x='Dim 1', y='Dim 2', hue='Group', data=df_vis, palette='coolwarm')
    plt.title(f'KMeans Cluster Visualization with {name_method}')
    plt.xlabel('Dim 1')
    plt.ylabel('Dim 2')
    plt.legend(title='Group')
    plt.tight_layout()

    if save_fig_dir is not None:
        os.makedirs(save_fig_dir, exist_ok=True)
        safe_name = name_method.replace(" ", "_").replace("-", "_")
        fig_path = os.path.join(save_fig_dir, f"tsne_clusters_{safe_name}.png")
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] TSNE figure ({name_method}) saved at: {fig_path}")
        plt.close()
    else:
        plt.show()
        plt.close()
    return graf

def visualization_emb_by_label(embeddings, labels, label_name='Age', name_method='PCA',
                               save_fig_dir=None, cmap='viridis', tsne_coords=None):
    """
    t-SNE + scatter plot colored by a continuous or categorical label.

    Args:
        embeddings: Array of representations (N, D)
        labels: Array of labels (N,) for coloring
        label_name: Name of the label for title and legend
        name_method: Name of the representation method
        save_fig_dir: Directory to save the figure
        cmap: Colormap for scatter plot
        tsne_coords: Precomputed t-SNE coordinates (optional, for reuse)

    Returns:
        t-SNE coordinates (N, 2)
    """
    if tsne_coords is None:
        graf = TSNE(n_components=2, random_state=42).fit_transform(embeddings)
    else:
        graf = tsne_coords

    df_vis = pd.DataFrame(graf, columns=['Dim 1', 'Dim 2'])
    df_vis[label_name] = labels

    plt.figure(figsize=(12, 9))

    # Determine if categorical or continuous
    unique_labels = np.unique(labels)
    is_categorical = len(unique_labels) <= 10

    if is_categorical:
        # Use discrete palette for few categories
        palette = sns.color_palette(cmap, n_colors=len(unique_labels))
        scatter = sns.scatterplot(
            x='Dim 1', y='Dim 2', hue=label_name, data=df_vis,
            palette=palette, alpha=0.7
        )
        plt.legend(title=label_name, bbox_to_anchor=(1.02, 1), loc='upper left')
    else:
        # Use continuous colormap
        scatter = plt.scatter(
            df_vis['Dim 1'], df_vis['Dim 2'],
            c=labels, cmap=cmap, alpha=0.7, s=20
        )
        cbar = plt.colorbar(scatter)
        cbar.set_label(label_name)

    plt.title(f't-SNE of {name_method} colored by {label_name}')
    plt.xlabel('Dim 1')
    plt.ylabel('Dim 2')
    plt.tight_layout()

    if save_fig_dir is not None:
        os.makedirs(save_fig_dir, exist_ok=True)
        safe_name = name_method.replace(" ", "_").replace("-", "_")
        safe_label = label_name.replace(" ", "_").replace("-", "_")
        fig_path = os.path.join(save_fig_dir, f"tsne_{safe_label}_{safe_name}.png")
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] t-SNE figure by {label_name} ({name_method}) saved at: {fig_path}")
        plt.close()
    else:
        plt.show()
        plt.close()
    return graf

def compute_distance_bounds(representations):
    """
    Computes the upper and lower distance bounds in the latent space.
    Args:
        representations: Array (N, D) of representations
    Returns:
        (min_dist, max_dist): Tuple with minimum and maximum pairwise distances
    """
    from sklearn.metrics.pairwise import euclidean_distances

    n_samples = representations.shape[0]
    if n_samples > 5000:
        # Sample for efficiency
        idx = np.random.choice(n_samples, size=5000, replace=False)
        sample = representations[idx]
    else:
        sample = representations

    distances = euclidean_distances(sample)

    # Ignore diagonal (distance to self = 0)
    np.fill_diagonal(distances, np.inf)
    min_dist = np.min(distances)

    np.fill_diagonal(distances, -np.inf)
    max_dist = np.max(distances)

    return min_dist, max_dist


def compute_subject_compactness(representations, subject_labels, min_dist, max_dist):
    """
    Computes the compactness of each subject's windows in the latent space.

    Measures the average distance between all windows of the same subject,
    normalized by the space bounds to allow comparison across methods.

    Returns:
        Normalized average compactness (0 = very compact, 1 = very dispersed)
    """
    from sklearn.metrics.pairwise import euclidean_distances

    unique_subjects = np.unique(subject_labels)
    subject_compactness = []

    for subject in unique_subjects:
        subject_mask = subject_labels == subject
        subject_reps = representations[subject_mask]

        if subject_reps.shape[0] < 2:
            continue

        pairwise_dist = euclidean_distances(subject_reps)
        upper_tri_idx = np.triu_indices(pairwise_dist.shape[0], k=1)
        distances = pairwise_dist[upper_tri_idx]

        if len(distances) == 0:
            continue

        if max_dist > min_dist:
            normalized = (distances - min_dist) / (max_dist - min_dist)
        else:
            normalized = np.zeros_like(distances)

        subject_compactness.append(normalized.mean())

    if len(subject_compactness) == 0:
        return np.nan

    return np.mean(subject_compactness)

def compute_session_compactness(representations, subject_labels, session_labels, min_dist, max_dist):
    """
    Computes the compactness of each subject's windows per session (age).

    Measures the average distance between windows of the same subject AND session,
    normalized by the space bounds to allow comparison across methods.

    Returns:
        Normalized average compactness (0 = very compact, 1 = very dispersed)
    """
    from sklearn.metrics.pairwise import euclidean_distances

    unique_subjects = np.unique(subject_labels)
    unique_sessions = np.unique(session_labels)
    session_compactness = []

    for subject in unique_subjects:
        for session in unique_sessions:
            mask = (subject_labels == subject) & (session_labels == session)
            group_reps = representations[mask]

            if group_reps.shape[0] < 2:
                continue

            pairwise_dist = euclidean_distances(group_reps)
            upper_tri_idx = np.triu_indices(pairwise_dist.shape[0], k=1)
            distances = pairwise_dist[upper_tri_idx]

            if len(distances) == 0:
                continue

            if max_dist > min_dist:
                normalized = (distances - min_dist) / (max_dist - min_dist)
            else:
                normalized = np.zeros_like(distances)

            session_compactness.append(normalized.mean())

    if len(session_compactness) == 0:
        return np.nan

    return np.mean(session_compactness)


def compute_subject_silhouette(representations, subject_labels):
    """
    Computes Silhouette Score using subjects as clusters.

    Measures how well-separated the subjects are in the latent space.
    Uses sklearn's standard metric.

    Returns:
        Silhouette Score [-1, 1] (higher is better, >0 indicates separation)
    """
    unique_subjects = np.unique(subject_labels)

    if len(unique_subjects) < 2:
        return np.nan

    return silhouette_score(representations, subject_labels)


def compute_session_silhouette(representations, subject_labels, session_labels):
    """
    Computes Silhouette Score using subject+session combinations as clusters.

    Measures how well-separated sessions of each subject are.

    Returns:
        Silhouette Score [-1, 1] (higher is better, >0 indicates separation)
    """
    combined_labels = np.array([
        f"{subj}_{sess}" for subj, sess in zip(subject_labels, session_labels)
    ])

    if len(np.unique(combined_labels)) < 2:
        return np.nan

    return silhouette_score(representations, combined_labels)


def compute_age_silhouette(representations, age_labels):
    """
    Computes Silhouette Score using ages as clusters.

    Measures how well-separated different ages are in the latent space.

    Returns:
        Silhouette Score [-1, 1] (higher is better, >0 indicates separation)
    """
    if len(np.unique(age_labels)) < 2:
        return np.nan

    return silhouette_score(representations, age_labels)


def compute_hopkins_statistic(representations, sample_size=None, random_state=42):
    """
    Computes the Hopkins Statistic to measure clustering tendency.

    Hopkins compares distances of real points vs uniformly random points.

    Returns:
        H ∈ [0, 1]:
        - H ≈ 0.5: random/uniform data (no structure)
        - H > 0.7: strong clustering tendency
        - H < 0.3: regular/uniform data
    """
    np.random.seed(random_state)

    N, D = representations.shape

    if sample_size is None:
        sample_size = min(int(N * 0.1), 100)
    sample_size = min(sample_size, N - 1)

    if sample_size < 2:
        return np.nan

    mins = representations.min(axis=0)
    maxs = representations.max(axis=0)

    sample_indices = np.random.choice(N, size=sample_size, replace=False)
    sample_points = representations[sample_indices]

    random_points = np.random.uniform(mins, maxs, size=(sample_size, D))

    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=2)
    nn.fit(representations)

    distances_real, _ = nn.kneighbors(sample_points)
    u_distances = distances_real[:, 1]

    distances_random, _ = nn.kneighbors(random_points)
    w_distances = distances_random[:, 0]

    sum_u = np.sum(u_distances)
    sum_w = np.sum(w_distances)

    if sum_u + sum_w == 0:
        return np.nan

    H = sum_w / (sum_u + sum_w)

    return H


def compute_hopkins_by_subject(representations, subject_labels, sample_size=None, random_state=42):
    """
    Computes Hopkins Statistic averaged per subject.

    For each subject, computes Hopkins on its samples, then averages.

    Returns:
        Average Hopkins statistic per subject
    """
    unique_subjects = np.unique(subject_labels)
    hopkins_scores = []

    for i, subj in enumerate(unique_subjects):
        mask = subject_labels == subj
        subj_reps = representations[mask]

        if len(subj_reps) < 10:
            continue

        H = compute_hopkins_statistic(
            subj_reps,
            sample_size=sample_size,
            random_state=random_state + i
        )

        if not np.isnan(H):
            hopkins_scores.append(H)

    if len(hopkins_scores) == 0:
        return np.nan

    return np.mean(hopkins_scores)


def compute_hopkins_by_age(representations, age_labels, sample_size=None, random_state=42):
    """
    Computes Hopkins Statistic averaged per age.

    For each age, computes Hopkins on samples of that age, then averages.

    Returns:
        Average Hopkins statistic per age
    """
    unique_ages = np.unique(age_labels)
    hopkins_scores = []

    for i, age in enumerate(unique_ages):
        mask = age_labels == age
        age_reps = representations[mask]

        if len(age_reps) < 10:
            continue

        H = compute_hopkins_statistic(
            age_reps,
            sample_size=sample_size,
            random_state=random_state + i
        )

        if not np.isnan(H):
            hopkins_scores.append(H)

    if len(hopkins_scores) == 0:
        return np.nan

    return np.mean(hopkins_scores)

def compute_session_silhouette_by_subject(representations, subject_labels, session_labels):
    """
    Computes the session Silhouette Score broken down by subject.

    For each subject, it computes the silhouette of sessions using only that
    subject's samples. Then it averages all silhouettes. This prevents variability
    between subjects from "contaminating" the session separation metric.

    Args:
        representations: Array (N, D) of representations
        subject_labels: Array (N,) with subject IDs
        session_labels: Array (N,) with session labels (age)

    Returns:
        Average Silhouette Score per subject [-1, 1]
    """
    unique_subjects = np.unique(subject_labels)
    silhouettes = []

    for subj in unique_subjects:
        # Mask for this subject
        mask = subject_labels == subj
        subj_reps = representations[mask]
        subj_sessions = session_labels[mask]

        # Need at least 2 distinct sessions with enough samples
        unique_sessions = np.unique(subj_sessions)
        if len(unique_sessions) < 2:
            continue

        # Compute silhouette of sessions within this subject
        try:
            sil = silhouette_score(subj_reps, subj_sessions)
            silhouettes.append(sil)
        except ValueError:
            # May fail if there are clusters with only one sample
            continue

    if len(silhouettes) == 0:
        return np.nan

    return np.mean(silhouettes)


def compute_subject_silhouette_by_age(representations, subject_labels, age_labels):
    """
    Computes the subject Silhouette Score broken down by age.

    For each age, it computes the silhouette of subjects using only the samples
    of that age. Then it averages all silhouettes. This prevents variability
    between ages from "contaminating" the subject separation metric.

    Args:
        representations: Array (N, D) of representations
        subject_labels: Array (N,) with subject IDs
        age_labels: Array (N,) with age labels

    Returns:
        Average Silhouette Score per age [-1, 1]
    """
    unique_ages = np.unique(age_labels)
    silhouettes = []

    for age in unique_ages:
        # Mask for this age
        mask = age_labels == age
        age_reps = representations[mask]
        age_subjects = subject_labels[mask]

        # Need at least 2 distinct subjects
        unique_subjects = np.unique(age_subjects)
        if len(unique_subjects) < 2:
            continue

        # Compute silhouette of subjects within this age
        try:
            sil = silhouette_score(age_reps, age_subjects)
            silhouettes.append(sil)
        except ValueError:
            # May fail if there are clusters with only one sample
            continue

    if len(silhouettes) == 0:
        return np.nan

    return np.mean(silhouettes)


def compute_davies_bouldin_by_subject(representations, subject_labels, session_labels):
    """
    Computes the session Davies-Bouldin Score broken down by subject.

    For each subject, it computes the Davies-Bouldin index of sessions using
    only that subject's samples. Then it averages all scores. This prevents
    variability between subjects from "contaminating" the metric.

    Args:
        representations: Array (N, D) of representations
        subject_labels: Array (N,) with subject IDs
        session_labels: Array (N,) with session/age labels

    Returns:
        Average Davies-Bouldin Score per subject (lower is better)
    """
    unique_subjects = np.unique(subject_labels)
    db_scores = []

    for subject in unique_subjects:
        # Mask for this subject
        mask = subject_labels == subject
        subj_reps = representations[mask]
        subj_sessions = session_labels[mask]

        # Need at least 2 distinct sessions
        unique_sessions = np.unique(subj_sessions)
        if len(unique_sessions) < 2:
            continue

        # Need at least 2 samples per session for DB
        valid = True
        for sess in unique_sessions:
            if np.sum(subj_sessions == sess) < 2:
                valid = False
                break
        if not valid:
            continue

        # Compute Davies-Bouldin of sessions within this subject
        try:
            db = davies_bouldin_score(subj_reps, subj_sessions)
            db_scores.append(db)
        except ValueError:
            continue

    if len(db_scores) == 0:
        return np.nan

    return np.mean(db_scores)


def compute_davies_bouldin_by_age(representations, subject_labels, age_labels):
    """
    Computes the subject Davies-Bouldin Score broken down by age.

    For each age, it computes the Davies-Bouldin index of subjects using only
    the samples of that age. Then it averages all scores. This prevents
    variability between ages from "contaminating" the subject separation metric.

    Args:
        representations: Array (N, D) of representations
        subject_labels: Array (N,) with subject IDs
        age_labels: Array (N,) with age labels

    Returns:
        Average Davies-Bouldin Score per age (lower is better)
    """
    unique_ages = np.unique(age_labels)
    db_scores = []

    for age in unique_ages:
        # Mask for this age
        mask = age_labels == age
        age_reps = representations[mask]
        age_subjects = subject_labels[mask]

        # Need at least 2 distinct subjects
        unique_subjects = np.unique(age_subjects)
        if len(unique_subjects) < 2:
            continue

        # Need at least 2 samples per subject for DB
        valid = True
        for subj in unique_subjects:
            if np.sum(age_subjects == subj) < 2:
                valid = False
                break
        if not valid:
            continue

        # Compute Davies-Bouldin of subjects within this age
        try:
            db = davies_bouldin_score(age_reps, age_subjects)
            db_scores.append(db)
        except ValueError:
            continue

    if len(db_scores) == 0:
        return np.nan

    return np.mean(db_scores)


def compute_clustering_metrics(methods_dict, meta=None, subject_col='subject', session_col='age'):
    """
    Computes clustering metrics for multiple methods.

    Args:
        methods_dict: {name: (representations, kmeans_model)}
        meta: DataFrame with metadata (optional, for subject/session compactness)
        subject_col: Name of the column for subjects
        session_col: Name of the column for sessions (age)

    Returns:
        DataFrame with metrics per method
    """
    results = []

    for method_name, (representations, kmeans_model) in methods_dict.items():
        labels = kmeans_model.labels_
        silhouette = silhouette_score(representations, labels)
        davies = davies_bouldin_score(representations, labels)
        calinski = calinski_harabasz_score(representations, labels)

        result = {
            "Method": method_name,
            "Silhouette": silhouette,
            "Davies-Bouldin": davies,
            "Calinski-Harabasz": calinski
        }

        # Compute compactness metrics if metadata is provided
        if meta is not None:
            min_dist, max_dist = compute_distance_bounds(representations)

            # Subject Compactness: average distance between windows of the same subject
            if subject_col in meta.columns:
                subject_labels = meta[subject_col].values
                subject_comp = compute_subject_compactness(representations, subject_labels, min_dist, max_dist)
                result["Subject-Compactness"] = subject_comp

                # Subject Silhouette: how well subjects are separated
                subject_sil = compute_subject_silhouette(representations, subject_labels)
                result["Subject-Silhouette"] = subject_sil

            # Session Compactness: average distance between windows of same subject AND session
            if subject_col in meta.columns and session_col in meta.columns:
                session_labels = meta[session_col].values
                session_comp = compute_session_compactness(representations, subject_labels, session_labels, min_dist, max_dist)
                result["Session-Compactness"] = session_comp

                # Session Silhouette: how well sessions are separated
                session_sil = compute_session_silhouette(representations, subject_labels, session_labels)
                result["Session-Silhouette"] = session_sil

            # Age Silhouette: how well ages are separated
            if session_col in meta.columns:
                age_labels = meta[session_col].values
                age_sil = compute_age_silhouette(representations, age_labels)
                result["Age-Silhouette"] = age_sil

            # Session Silhouette by Subject: average of session silhouettes per subject
            if subject_col in meta.columns and session_col in meta.columns:
                session_sil_by_subj = compute_session_silhouette_by_subject(representations, subject_labels, session_labels)
                result["Session-Sil-by-Subject"] = session_sil_by_subj

            # Subject Silhouette by Age: average of subject silhouettes per age
            if subject_col in meta.columns and session_col in meta.columns:
                subj_sil_by_age = compute_subject_silhouette_by_age(representations, subject_labels, age_labels)
                result["Subject-Sil-by-Age"] = subj_sil_by_age

            # Session Davies-Bouldin by Subject
            if subject_col in meta.columns and session_col in meta.columns:
                session_db_by_subj = compute_davies_bouldin_by_subject(representations, subject_labels, session_labels)
                result["Session-DB-by-Subject"] = session_db_by_subj

            # Subject Davies-Bouldin by Age
            if subject_col in meta.columns and session_col in meta.columns:
                subj_db_by_age = compute_davies_bouldin_by_age(representations, subject_labels, age_labels)
                result["Subject-DB-by-Age"] = subj_db_by_age

            # Global Hopkins Statistic: clustering tendency in the full space
            hopkins_global = compute_hopkins_statistic(representations)
            result["Hopkins-Global"] = hopkins_global

            # Hopkins averaged by subject: is there structure within each subject?
            if subject_col in meta.columns:
                hopkins_by_subj = compute_hopkins_by_subject(representations, subject_labels)
                result["Hopkins-by-Subject"] = hopkins_by_subj

            # Hopkins averaged by age: is there structure within each age group?
            if session_col in meta.columns:
                hopkins_by_age = compute_hopkins_by_age(representations, age_labels)
                result["Hopkins-by-Age"] = hopkins_by_age

        results.append(result)

    return pd.DataFrame(results)


def compute_similarity_matrix(methods_dict):
    """
    Computes the average cosine similarity matrix between the
    representations of different methods.
    """
    method_names = list(methods_dict.keys())
    sim_matrix = pd.DataFrame(index=method_names, columns=method_names, dtype=float)

    for name1 in method_names:
        rep1 = methods_dict[name1][0]
        for name2 in method_names:
            rep2 = methods_dict[name2][0]
            sim = cosine_similarity(rep1, rep2)
            sim_mean = np.mean(sim)
            sim_matrix.loc[name1, name2] = sim_mean

    return sim_matrix.astype(float)

def split_dataset(X, train_percentaje=0.8):
    """
    Converts a NumPy array to a Torch tensor and splits it into train/val.
    """
    data = torch.tensor(X, dtype=torch.float32)  # (N, C, T)

    train_size = int(train_percentaje * X.shape[0])
    val_size = X.shape[0] - train_size
    return random_split(TensorDataset(data, data), [train_size, val_size])

def create_dataloader(train_data, val_data, batch_size=128):
    """
    Creates train and validation dataloaders.
    """
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader

def found_k_clusters(embeddings_np, filename="cluster_metrics.png"):
    sec = range(2, 31)
    inertias, sl_scores, db_scores, ch_scores = [], [], [], []

    for k in sec:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto').fit(embeddings_np)
        inertias.append(kmeans.inertia_)
        sl_scores.append(silhouette_score(embeddings_np, kmeans.labels_))
        db_scores.append(davies_bouldin_score(embeddings_np, kmeans.labels_))
        ch_scores.append(calinski_harabasz_score(embeddings_np, kmeans.labels_))

    elbow_data = pd.DataFrame({
        'Clusters (k)': list(sec),
        'Inertia': inertias
    })

    silhouette_data = pd.DataFrame({
        'Clusters (k)': list(sec),
        'Silhouette Score': sl_scores
    })

    db_data = pd.DataFrame({
        'Clusters (k)': list(sec),
        'Davies-Bouldin Index': db_scores
    })

    ch_data = pd.DataFrame({
        'Clusters (k)': list(sec),
        'Calinski-Harabasz Score': ch_scores
    })

    # Four plots in a single figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sns.lineplot(data=elbow_data, x='Clusters (k)', y='Inertia', marker='o', color='blue', ax=axes[0,0])
    axes[0,0].set_title('Elbow Method - Inertia')
    axes[0,0].set_xlabel('Number of Clusters (k)')
    axes[0,0].set_ylabel('Inertia')
    axes[0,0].grid(True, linestyle='--', alpha=0.7)

    sns.lineplot(data=silhouette_data, x='Clusters (k)', y='Silhouette Score', marker='o', color='green', ax=axes[0,1])
    axes[0,1].set_title('Silhouette')
    axes[0,1].set_xlabel('Number of Clusters (k)')
    axes[0,1].set_ylabel('Silhouette')
    axes[0,1].grid(True, linestyle='--', alpha=0.7)

    sns.lineplot(data=db_data, x='Clusters (k)', y='Davies-Bouldin Index', marker='o', color='red', ax=axes[1,0])
    axes[1,0].set_title('Davies-Bouldin')
    axes[1,0].set_xlabel('Number of Clusters (k)')
    axes[1,0].set_ylabel('Davies-Bouldin')
    axes[1,0].grid(True, linestyle='--', alpha=0.7)

    sns.lineplot(data=ch_data, x='Clusters (k)', y='Calinski-Harabasz Score', marker='o', color='purple', ax=axes[1,1])
    axes[1,1].set_title('Calinski-Harabasz')
    axes[1,1].set_xlabel('Number of Clusters (k)')
    axes[1,1].set_ylabel('Calinski-Harabasz')
    axes[1,1].grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close(fig) 


def infer_embeddings_in_batches(model, X_data, batch_size=512, device='cuda'):
    model.eval()
    all_embeddings = []

    with torch.no_grad():
        for i in range(0, len(X_data), batch_size):
            batch = X_data[i:i+batch_size]
            batch_tensor = torch.tensor(batch, dtype=torch.float32).to(device)
            batch_embeddings = model.get_embedding(batch_tensor)
            all_embeddings.append(batch_embeddings.cpu())

    # Concatenate all embeddings into a NumPy array
    return torch.cat(all_embeddings, dim=0).numpy()

def plot_random_samples_by_age(meta, X, age, subject_ids, patient_id_column="subject"):
    """
    Selects and plots random EEG windows for patients of a specific age.

    Parameters
    ----------
    meta : pd.DataFrame
        Metadata with columns 'age' and patient_id_column.
    X : np.ndarray
        EEG data in shape (n_samples, n_channels, n_timepoints).
    age : int
        Age of interest.
    subject_ids : list of str
        List of patient IDs to plot.
    patient_id_column : str, optional
        Name of the column in meta containing patient IDs.
    """
    # Filter indices and IDs for the specified age
    mask_age = meta['age'] == age
    indices_age = meta[mask_age].index.to_numpy()
    patient_ids_age = meta.loc[mask_age, patient_id_column].to_numpy()

    # Get indices and samples
    idx_list = []
    samples = []
    for sid in subject_ids:
        indices = indices_age[patient_ids_age == sid]
        if len(indices) == 0:
            raise ValueError(f"No patient {sid} found with age {age}")
        idx = random.choice(indices)
        idx_list.append(idx)
        samples.append(X[idx])

    n_channels = samples[0].shape[0]
    fig, axs = plt.subplots(1, len(samples), figsize=(8 * len(samples), 8), sharey=True)
    if len(samples) == 1:
        axs = [axs]  # Ensure iterable

    for i, (sample, sid, idx) in enumerate(zip(samples, subject_ids, idx_list)):
        for ch in range(n_channels):
            axs[i].plot(sample[ch] + ch * 10, label=f'Channel {ch + 1}' if i == 0 else "")
        axs[i].set_title(f"{sid} (index {idx})")
        axs[i].set_xlabel("Time (samples)")
        axs[i].set_yticks([])
        axs[i].grid(True)

    axs[0].set_ylabel("Amplitude + offset (different channels)")
    plt.tight_layout()
    plt.show()

    return idx_list, samples

def visual_clusters(
    embeddings,
    edad,
    n_clusters=2,
    random_state=42,
):
    """
    - Applies KMeans and t-SNE on embeddings.
    - Renames clusters so that 0 has the MOST patients, 1 the next, etc.
    - Plots TSNE with global colors from CLUSTER_COLORS_HEX.
    - Returns kmeans (with relabeled labels) and tsne_result.
    """

    # -----------------------
    # 1) KMeans
    # -----------------------
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init='auto'
    ).fit(embeddings)

    labels_original = kmeans.labels_

    # -----------------------
    # 2) Relabel clusters by sample count (approx number of windows)
    #    0 = largest cluster, 1 = next, etc.
    # -----------------------
    unique, counts = np.unique(labels_original, return_counts=True)
    # sort by descending size
    order = unique[np.argsort(-counts)]
    remap = {old: new for new, old in enumerate(order)}

    labels_std = np.array([remap[l] for l in labels_original])
    kmeans.labels_ = labels_std  # VERY IMPORTANT: the entire pipeline will use this

    # -----------------------
    # 3) TSNE
    # -----------------------
    tsne = TSNE(n_components=2, random_state=random_state)
    tsne_result = tsne.fit_transform(embeddings)

    df_visualizacion = pd.DataFrame(tsne_result, columns=['Dim 1', 'Dim 2'])
    df_visualizacion['Cluster'] = labels_std

    # -----------------------
    # 4) Consistent colors
    # -----------------------
    unique_clusters = sorted(df_visualizacion['Cluster'].unique())
    palette = {c: CLUSTER_COLORS_HEX.get(c, "#000000") for c in unique_clusters}

    plt.figure(figsize=(12, 9))
    sns.scatterplot(
        x='Dim 1',
        y='Dim 2',
        hue='Cluster',
        data=df_visualizacion,
        palette=palette
    )
    plt.title(f'SimCLR Cluster Visualization (age = {edad})')
    plt.xlabel('Dim 1')
    plt.ylabel('Dim 2')
    plt.legend(title='Cluster')
    plt.tight_layout()

    return kmeans, tsne_result

def plot_patient_cluster_distribution(
    df_visualizacion,
    filename="patient.png",
    figsize=(16, 8),
    cluster_color_map=None,
):
    """
    Generates a stacked bar chart with the distribution of windows
    per patient and cluster, using global cluster colors.
    """

    # Group and count
    conteo = (
        df_visualizacion
        .groupby(['Paciente', 'Cluster'])
        .size()
        .unstack(fill_value=0)
    )
    # maintain original patient order
    conteo = conteo.reindex(df_visualizacion['Paciente'].unique(), axis=0)

    unique_clusters = sorted(conteo.columns)

    # Colors consistent with TSNE and Sankey
    if cluster_color_map is None:
        cluster_color_map = CLUSTER_COLORS_HEX

    colors = [cluster_color_map.get(c, "#000000") for c in unique_clusters]
    color_map = {c: cluster_color_map.get(c, "#000000") for c in unique_clusters}

    ax = conteo.plot(
        kind='bar',
        stacked=True,
        figsize=figsize,
        color=colors
    )

    plt.title('Window distribution per patient and cluster')
    plt.xlabel('Patient ID')
    plt.ylabel('Number of windows')
    plt.xticks(rotation=90)
    plt.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    return color_map

def plot_cluster_metadata_distributions(meta, kmeans_labels, color_map,
                                        age_filter=6,
                                        categorical_cols=None, continuous_cols=None):
    """
    Distribution plots per cluster for categorical and continuous variables.
    Scaled to percentages with median line in histograms.
    """
    if categorical_cols is None:
        categorical_cols = []
    if continuous_cols is None:
        continuous_cols = []

    meta_cluster = meta[meta['age'] == age_filter].copy()
    meta_cluster = meta_cluster.assign(cluster=kmeans_labels)

    def rice_bins(data):
        data = np.asarray(data)
        data = data[~np.isnan(data)]
        return int(np.ceil(2 * (len(data) ** (1/3)))) if len(data) >= 2 else 1

    # === CATEGORICAL ===
    for col in categorical_cols:
        fig, axes = plt.subplots(
            1, meta_cluster['cluster'].nunique(),
            figsize=(5 * meta_cluster['cluster'].nunique(), 4),
            sharey=True
        )
        if meta_cluster['cluster'].nunique() == 1:
            axes = [axes]
        for i, clust in enumerate(sorted(meta_cluster['cluster'].unique())):
            ax = axes[i]
            cluster_data = meta_cluster.loc[meta_cluster['cluster'] == clust, col]
            counts = cluster_data.value_counts(dropna=False)
            total = counts.sum()
            percentages = (counts / total * 100).sort_index()

            percentages.plot(kind='bar', ax=ax, color=color_map.get(clust, 'gray'))
            ax.set_title(f'{col} - Cluster {clust}')
            ax.set_xlabel(col)
            ax.set_ylabel('Percentage (%)')
        plt.tight_layout()
        plt.show()

    # === CONTINUOUS ===
    for col in continuous_cols:
        fig, axes = plt.subplots(
            1, meta_cluster['cluster'].nunique(),
            figsize=(5 * meta_cluster['cluster'].nunique(), 4),
            sharey=True
        )
        if meta_cluster['cluster'].nunique() == 1:
            axes = [axes]

        total_age = meta_cluster.shape[0]  # total windows at this age
        total_valid_age = meta_cluster[col].dropna().shape[0]  # total valid windows for this attribute

        for i, clust in enumerate(sorted(meta_cluster['cluster'].unique())):
            ax = axes[i]
            cluster_data = meta_cluster.loc[meta_cluster['cluster'] == clust, col].dropna()
            n = len(cluster_data)

            # % representation within valid samples (sums to 100)
            perc_valid = (n / total_valid_age * 100) if total_valid_age > 0 else 0
            # % of total windows of this age
            perc_age = (n / total_age * 100) if total_age > 0 else 0

            if n > 0:
                bins = rice_bins(cluster_data)
                ax.hist(cluster_data, bins=bins, alpha=0.7,
                        color=color_map.get(clust, 'gray'),
                        weights=np.ones(len(cluster_data)) / len(cluster_data) * 100)  # Normalize to %
                median_val = np.median(cluster_data)
                ax.axvline(median_val, color='red', linestyle='--',
                           label=f'Median: {median_val:.2f}')

                ax.set_title(
                    f'{col} - Cluster {clust} '
                    f'({n}/{total_valid_age} {perc_valid:.1f}% T: {perc_age:.1f}% age)'
                )
                ax.legend()
            else:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=12)
                ax.set_title(
                    f'{col} - Cluster {clust} '
                    f'(n=0/{total_valid_age}, 0% valid, 0% age)'
                )

            ax.set_xlabel(col)
            ax.set_ylabel('Percentage (%)')
        plt.tight_layout()
        plt.show()

def save_model(model, save_dir, filename="contrastive_model.pth"):
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, filename)
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")