"""Expected values are the accepted recordings in `tests.dataSamples.namesRegistered`."""
from __future__ import annotations

from analyzeAudio import (
	getListAvailableAudioAspects, getListAvailableAudioContests, getListAvailableAudioMetadata, printAvailableAudioAspects,
	printAvailableAudioContests, printAvailableAudioMetadata)
from tests import assertEqualTo
from tests.dataSamples.namesRegistered import listNamesAspect, listNamesContest, listNamesMetadata
from typing import TYPE_CHECKING
import pytest

if TYPE_CHECKING:
	from hunterMakesPy import CallableFunction

@pytest.mark.parametrize('getListAvailable, expected', (
	pytest.param(getListAvailableAudioAspects, listNamesAspect, id='getListAvailableAudioAspects'),
	pytest.param(getListAvailableAudioContests, listNamesContest, id='getListAvailableAudioContests'),
	pytest.param(getListAvailableAudioMetadata, listNamesMetadata, id='getListAvailableAudioMetadata'),
))
def test_getListAvailable(getListAvailable: CallableFunction[[], list[str]], expected: list[str]) -> None:
	assertEqualTo(getListAvailable(), expected, getListAvailable.__name__)

@pytest.mark.parametrize('printAvailable, expected', (
	pytest.param(printAvailableAudioAspects, listNamesAspect, id='printAvailableAudioAspects'),
	pytest.param(printAvailableAudioContests, listNamesContest, id='printAvailableAudioContests'),
	pytest.param(printAvailableAudioMetadata, listNamesMetadata, id='printAvailableAudioMetadata'),
))
def test_printAvailableNamesWritesToStdout(printAvailable: CallableFunction[[], None], expected: list[str], capsys: pytest.CaptureFixture[str]) -> None:
	"""Each console script target writes its names to stdout and returns None (exit status 0)."""
	returnValue = printAvailable()
	captured = capsys.readouterr()
	assertEqualTo(returnValue, None, printAvailable.__name__)
	assertEqualTo(captured.out, ''.join(f'{name}\n' for name in expected), printAvailable.__name__)
	assertEqualTo(captured.err, '', printAvailable.__name__)
