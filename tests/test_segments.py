"""Tests for segment-level analysis."""

import pytest
import pandas as pd
import numpy as np

from experiment_engine.segments import (
    analyze_segment,
    segment_analysis,
    segment_summary
)


class TestAnalyzeSegment:
    """Tests for single segment analysis."""

    def test_analyzes_segment_correctly(self):
        """Should analyze a single segment."""
        df = pd.DataFrame({
            'segment': ['A'] * 100,
            'version': ['gate_30'] * 50 + ['gate_40'] * 50,
            'metric': np.concatenate([
                np.random.binomial(1, 0.10, 50),
                np.random.binomial(1, 0.15, 50)
            ])
        })

        result = analyze_segment(df, 'segment', 'A', 'metric')

        assert result['segment'] == 'A'
        assert result['status'] == 'ANALYZED'

    def test_insufficient_data_warning(self):
        """Should flag insufficient data."""
        df = pd.DataFrame({
            'segment': ['A'] * 5,
            'version': ['gate_30'] * 3 + ['gate_40'] * 2,
            'metric': [0, 1, 0, 1, 0]
        })

        result = analyze_segment(df, 'segment', 'A', 'metric')

        assert result['status'] == 'INSUFFICIENT_DATA'

    def test_returns_correct_sample_sizes(self):
        """Should return correct sample sizes."""
        df = pd.DataFrame({
            'segment': ['A'] * 100,
            'version': ['gate_30'] * 70 + ['gate_40'] * 30,
            'metric': np.zeros(100)
        })

        result = analyze_segment(df, 'segment', 'A', 'metric')

        assert result['n_control'] == 70
        assert result['n_treatment'] == 30


class TestSegmentAnalysis:
    """Tests for multi-segment analysis."""

    def test_analyzes_multiple_segments(self):
        """Should analyze multiple segments."""
        df = pd.DataFrame({
            'segment': ['A'] * 50 + ['B'] * 50,
            'version': ['gate_30'] * 50 + ['gate_40'] * 50,
            'metric': np.zeros(100)
        })

        result = segment_analysis(df, ['segment'], 'metric')

        assert len(result) == 2

    def test_handles_multiple_columns(self):
        """Should handle multiple segment columns."""
        df = pd.DataFrame({
            'seg1': ['A'] * 50 + ['B'] * 50,
            'seg2': ['X', 'Y'] * 50,
            'version': ['gate_30'] * 50 + ['gate_40'] * 50,
            'metric': np.random.binomial(1, 0.5, 100)
        })

        result = segment_analysis(df, ['seg1', 'seg2'], 'metric')

        # 2 values in seg1 + 2 values in seg2 = 4 segments total
        assert len(result) == 4

    def test_returns_dataframe(self):
        """Should return pandas DataFrame."""
        df = pd.DataFrame({
            'segment': ['A'] * 50 + ['B'] * 50,
            'version': ['gate_30'] * 50 + ['gate_40'] * 50,
            'metric': np.random.binomial(1, 0.5, 100)
        })

        result = segment_analysis(df, ['segment'], 'metric')

        assert isinstance(result, pd.DataFrame)


class TestSegmentSummary:
    """Tests for segment summary statistics."""

    def test_summary_counts_analyzed(self):
        """Should count analyzed segments."""
        segment_df = pd.DataFrame({
            'segment': ['A', 'B'],
            'status': ['ANALYZED', 'INSUFFICIENT_DATA'],
            'uplift': [0.05, 0.0],
            'p_value': [0.04, 0.1],
            'n_control': [100, 5],
            'n_treatment': [100, 5],
            'relative_uplift': [0.5, 0],
            'verdict': ['SHIP', 'KEEP RUNNING']
        })

        result = segment_summary(segment_df)

        assert result['n_analyzed'] == 1

    def test_summary_uplift_statistics(self):
        """Should compute uplift statistics."""
        segment_df = pd.DataFrame({
            'segment': ['A', 'B', 'C'],
            'status': ['ANALYZED', 'ANALYZED', 'ANALYZED'],
            'uplift': [0.05, 0.10, 0.15],
            'p_value': [0.04, 0.02, 0.01],
            'n_control': [100, 100, 100],
            'n_treatment': [100, 100, 100],
            'relative_uplift': [0.5, 1.0, 1.5],
            'verdict': ['SHIP', 'SHIP', 'SHIP']
        })

        result = segment_summary(segment_df)

        assert result['uplift_mean'] == pytest.approx(0.10, rel=0.01)

    def test_heterogeneity_detection(self):
        """Should detect heterogeneous effects."""
        segment_df = pd.DataFrame({
            'segment': ['A', 'B', 'C', 'D'],
            'status': ['ANALYZED'] * 4,
            'uplift': [0.01, 0.02, 0.50, 0.48],  # Mixed effects
            'p_value': [0.1, 0.2, 0.001, 0.001],
            'n_control': [100, 100, 100, 100],
            'n_treatment': [100, 100, 100, 100],
            'relative_uplift': [0.1, 0.2, 0.5, 0.48],
            'verdict': ['SHIP', 'SHIP', 'SHIP', 'SHIP']
        })

        result = segment_summary(segment_df)

        # High variance in uplifts indicates heterogeneity
        assert result['is_heterogeneous'] == True

    def test_no_heterogeneity_same_effects(self):
        """Should not flag homogeneous effects."""
        segment_df = pd.DataFrame({
            'segment': ['A', 'B', 'C'],
            'status': ['ANALYZED'] * 3,
            'uplift': [0.10, 0.11, 0.09],
            'p_value': [0.04, 0.03, 0.05],
            'n_control': [100, 100, 100],
            'n_treatment': [100, 100, 100],
            'relative_uplift': [1.0, 1.1, 0.9],
            'verdict': ['SHIP', 'SHIP', 'SHIP']
        })

        result = segment_summary(segment_df)

        assert result['is_heterogeneous'] == False