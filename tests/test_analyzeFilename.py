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
from functools import partial
from itertools import filterfalse, product as CartesianProduct, starmap
from tests import assert_approx
from tests.dataSamples.audioFiles import lookupPathFilenamesAudio
from typing import TYPE_CHECKING
import platform
import pytest
import shutil
import sys

if TYPE_CHECKING:
	from hunterMakesPy import CallableFunction
	from pathlib import Path

pytestmark: pytest.MarkDecorator = pytest.mark.skipif(shutil.which('ffprobe') is None, reason='Each analyzer runs FFprobe, which is not in PATH.')

@pytest.mark.parametrize(('pathFilename', 'analyzer'), (
	*starmap(
		partial(pytest.param, marks=pytest.mark.xfail(
			sys.platform == 'darwin' and platform.machine() == 'arm64', raises=AssertionError, strict=True
			, reason='The values of the FFmpeg filter `aspectralstats` depend on the CPU instructions: analyzeAudio issue 13.'))
		, boxOfAspectsArm64 := (
			(lookupPathFilenamesAudio['ch2_44100_04s_LUFS10_RelGate'], analyzeSpectral_kurtosis_mean),
			(lookupPathFilenamesAudio['ch2_44100_04s_LUFS10_RelGate'], analyzeSpectral_skewness_mean),
			(lookupPathFilenamesAudio['ch2_48000_04s_LUFS10_RelGate'], analyzeSpectral_centroid_mean),
			(lookupPathFilenamesAudio['ch2_48000_04s_LUFS10_RelGate'], analyzeSpectral_kurtosis_mean),
			(lookupPathFilenamesAudio['ch2_48000_04s_LUFS10_RelGate'], analyzeSpectral_skewness_mean),
			(lookupPathFilenamesAudio['ch2_48000_04s_LUFS10_RelGate'], analyzeSpectral_spread_mean),
		)),
	*filterfalse(boxOfAspectsArm64.__contains__, CartesianProduct(lookupPathFilenamesAudio.values(), (
		analyzeAbs_Peak_countTotal, analyzeBit_depthMean, analyzeCrest_factorMean, analyzeDC_offsetMean, analyzeDynamic_rangeOverall,
		analyzeEntropyMean, analyzeFlat_factorMean, analyzeLRAOverall, analyzeLUFShighOverall, analyzeLUFSIntegratedOverall, analyzeLUFSlowOverall,
		analyzeLUFSMomentaryOverall, analyzeLUFSShortTermOverall, analyzeMax_differenceOverall, analyzeMax_levelOverall,
		analyzeMean_differenceMean, analyzeMin_differenceOverall, analyzeMin_levelOverall, analyzeNoise_floor_countTotal,
		analyzeNoise_floorOverall, analyzeNumber_of_samplesTotal, analyzePeak_countTotal, analyzePeak_levelOverall, analyzeRMS_differenceOverall,
		analyzeRMS_levelOverall, analyzeRMS_peakOverall, analyzeRMS_troughOverall, analyzeSpectral_centroid_mean, analyzeSpectral_crest_mean,
		analyzeSpectral_decrease_mean, analyzeSpectral_entropy_mean, analyzeSpectral_flatness_mean, analyzeSpectral_flux_mean,
		analyzeSpectral_kurtosis_mean, analyzeSpectral_mean_mean, analyzeSpectral_rolloff_mean, analyzeSpectral_skewness_mean,
		analyzeSpectral_slope_mean, analyzeSpectral_spread_mean, analyzeSpectral_variance_mean, analyzeTruePeakOverall,
		analyzeZero_crossings_rateOverall, analyzeZero_crossingsTotal,
	))),
), ids=dict(zip(lookupPathFilenamesAudio.values(), lookupPathFilenamesAudio.keys(), strict=True)).get, indirect=['pathFilename'])
def test_aspectFilename(analyzer: CallableFunction[[Path], float | None], pathFilename: Path, expectedAspect: float | None) -> None:
	assert_approx(analyzer(pathFilename), expectedAspect, 1e-6, 1e-12, analyzer.__name__, pathFilename.name)
