"""Expected values are the accepted recordings in `tests.dataSamples.expected.expectedFilename`."""
from __future__ import annotations

from analyzeAudio.analyzeFilename import (
	analyzeAbs_Peak_countTotal, analyzeBit_depthMean, analyzeCrest_factorMean, analyzeDC_offsetMean, analyzeDynamic_rangeOverall,
	analyzeEntropyMean, analyzeFlat_factorMean, analyzeLRAOverall, analyzeLUFShighOverall, analyzeLUFSIntegratedOverall, analyzeLUFSlowOverall,
	analyzeLUFSMomentaryOverall, analyzeLUFSShortTermOverall, analyzeMax_differenceOverall, analyzeMax_levelOverall,
	analyzeMean_differenceMean, analyzeMin_differenceOverall, analyzeMin_levelOverall, analyzeNoise_floor_countTotal,
	analyzeNoise_floorOverall, analyzeNumber_of_samplesTotal, analyzePeak_countTotal, analyzePeak_levelOverall, analyzeRMS_differenceOverall,
	analyzeRMS_levelOverall, analyzeRMS_peakOverall, analyzeRMS_troughOverall, analyzeSpectral_centroid_mean, analyzeSpectral_crest_mean,
	analyzeSpectral_decrease_mean, analyzeSpectral_entropy_mean, analyzeSpectral_flatness_mean, analyzeSpectral_flux_mean,
	analyzeSpectral_kurtosis_mean, analyzeSpectral_mean_mean, analyzeSpectral_rolloff_mean, analyzeSpectral_skewness_mean,
	analyzeSpectral_slope_mean, analyzeSpectral_spread_mean, analyzeSpectral_variance_mean, analyzeTruePeakOverall,
	analyzeZero_crossings_rateOverall, analyzeZero_crossingsTotal)
from tests import assert_approx
from typing import TYPE_CHECKING
import pytest
import shutil

if TYPE_CHECKING:
	from hunterMakesPy import CallableFunction
	from pathlib import Path

pytestmark: pytest.MarkDecorator = pytest.mark.skipif(shutil.which('ffprobe') is None, reason='Each analyzer runs FFprobe, which is not in PATH.')

@pytest.mark.parametrize('analyzer, pytest_rel', (
	pytest.param(analyzeAbs_Peak_countTotal, 1e-6, id='analyzeAbs_Peak_countTotal'),
	pytest.param(analyzeBit_depthMean, 1e-6, id='analyzeBit_depthMean'),
	pytest.param(analyzeCrest_factorMean, 1e-6, id='analyzeCrest_factorMean'),
	pytest.param(analyzeDC_offsetMean, 1e-6, id='analyzeDC_offsetMean'),
	pytest.param(analyzeDynamic_rangeOverall, 1e-6, id='analyzeDynamic_rangeOverall'),
	pytest.param(analyzeEntropyMean, 1e-6, id='analyzeEntropyMean'),
	pytest.param(analyzeFlat_factorMean, 1e-6, id='analyzeFlat_factorMean'),
	pytest.param(analyzeLRAOverall, 1e-6, id='analyzeLRAOverall'),
	pytest.param(analyzeLUFShighOverall, 1e-6, id='analyzeLUFShighOverall'),
	pytest.param(analyzeLUFSIntegratedOverall, 1e-6, id='analyzeLUFSIntegratedOverall'),
	pytest.param(analyzeLUFSlowOverall, 1e-6, id='analyzeLUFSlowOverall'),
	pytest.param(analyzeLUFSMomentaryOverall, 1e-6, id='analyzeLUFSMomentaryOverall'),
	pytest.param(analyzeLUFSShortTermOverall, 1e-6, id='analyzeLUFSShortTermOverall'),
	pytest.param(analyzeMax_differenceOverall, 1e-6, id='analyzeMax_differenceOverall'),
	pytest.param(analyzeMax_levelOverall, 1e-6, id='analyzeMax_levelOverall'),
	pytest.param(analyzeMean_differenceMean, 1e-6, id='analyzeMean_differenceMean'),
	pytest.param(analyzeMin_differenceOverall, 1e-6, id='analyzeMin_differenceOverall'),
	pytest.param(analyzeMin_levelOverall, 1e-6, id='analyzeMin_levelOverall'),
	pytest.param(analyzeNoise_floor_countTotal, 1e-6, id='analyzeNoise_floor_countTotal'),
	pytest.param(analyzeNoise_floorOverall, 1e-6, id='analyzeNoise_floorOverall'),
	pytest.param(analyzeNumber_of_samplesTotal, 1e-6, id='analyzeNumber_of_samplesTotal'),
	pytest.param(analyzePeak_countTotal, 1e-6, id='analyzePeak_countTotal'),
	pytest.param(analyzePeak_levelOverall, 1e-6, id='analyzePeak_levelOverall'),
	pytest.param(analyzeRMS_differenceOverall, 1e-6, id='analyzeRMS_differenceOverall'),
	pytest.param(analyzeRMS_levelOverall, 1e-6, id='analyzeRMS_levelOverall'),
	pytest.param(analyzeRMS_peakOverall, 1e-6, id='analyzeRMS_peakOverall'),
	pytest.param(analyzeRMS_troughOverall, 1e-6, id='analyzeRMS_troughOverall'),
	pytest.param(analyzeSpectral_centroid_mean, 2e-6, id='analyzeSpectral_centroid_mean'),
	pytest.param(analyzeSpectral_crest_mean, 1e-6, id='analyzeSpectral_crest_mean'),
	pytest.param(analyzeSpectral_decrease_mean, 1e-6, id='analyzeSpectral_decrease_mean'),
	pytest.param(analyzeSpectral_entropy_mean, 1e-6, id='analyzeSpectral_entropy_mean'),
	pytest.param(analyzeSpectral_flatness_mean, 1e-6, id='analyzeSpectral_flatness_mean'),
	pytest.param(analyzeSpectral_flux_mean, 1e-6, id='analyzeSpectral_flux_mean'),
	pytest.param(analyzeSpectral_kurtosis_mean, 5e-5, id='analyzeSpectral_kurtosis_mean'),
	pytest.param(analyzeSpectral_mean_mean, 1e-6, id='analyzeSpectral_mean_mean'),
	pytest.param(analyzeSpectral_rolloff_mean, 1e-6, id='analyzeSpectral_rolloff_mean'),
	pytest.param(analyzeSpectral_skewness_mean, 2e-5, id='analyzeSpectral_skewness_mean'),
	pytest.param(analyzeSpectral_slope_mean, 1e-6, id='analyzeSpectral_slope_mean'),
	pytest.param(analyzeSpectral_spread_mean, 1e-5, id='analyzeSpectral_spread_mean'),
	pytest.param(analyzeSpectral_variance_mean, 1e-6, id='analyzeSpectral_variance_mean'),
	pytest.param(analyzeTruePeakOverall, 1e-6, id='analyzeTruePeakOverall'),
	pytest.param(analyzeZero_crossings_rateOverall, 1e-6, id='analyzeZero_crossings_rateOverall'),
	pytest.param(analyzeZero_crossingsTotal, 1e-6, id='analyzeZero_crossingsTotal'),
))
def test_aspectFilename(analyzer: CallableFunction[[Path], float | None], pytest_rel: float, pathFilename: Path, expectedAspect: float | None) -> None:
	"""The FFmpeg filter `aspectralstats` depends on the CPU instructions, so four analyzers have a relative tolerance larger than 1e-6."""
	assert_approx(analyzer(pathFilename), expectedAspect, pytest_rel, 1e-12, analyzer.__name__, pathFilename.name)
