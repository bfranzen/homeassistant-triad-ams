"""Unit tests for Triad AMS DSP protocol commands, coordinator cache, and entities."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from custom_components.triad_ams import button, number, select, switch
from custom_components.triad_ams.connection import TriadConnection
from custom_components.triad_ams.coordinator import (
    TriadCoordinator,
    TriadCoordinatorConfig,
)
from custom_components.triad_ams.dsp_common import cleanup_platform_entities
from tests.conftest import create_async_mock_method


def _make_entry() -> MagicMock:
    """Create a mock Triad AMS config entry with active outputs and inputs."""
    entry = MagicMock(spec=ConfigEntry)
    entry.entry_id = "entry_dsp_1"
    entry.title = "Triad AMS 8"
    entry.data = {
        "host": "192.168.1.202",
        "port": 52000,
        "model": "AMS8",
        "input_count": 8,
        "output_count": 8,
    }
    entry.options = {
        "active_outputs": [1, 4],
        "active_inputs": [1, 2],
        "input_links": {},
    }
    return entry


def _make_hass_with_registry() -> tuple[MagicMock, MagicMock]:
    """Create a mock HomeAssistant and mock entity registry."""
    hass = MagicMock(spec=HomeAssistant)
    hass.states = MagicMock()
    hass.states.get = MagicMock(return_value=None)
    registry = MagicMock()
    registry.async_get_entity_id = MagicMock(return_value=None)
    registry.entities = {}
    return hass, registry


class TestTriadConnectionDsp:
    """Test TriadConnection FF 55 DSP encoding, parsing, and commands."""

    def test_encode_db_offset(self) -> None:
        """Verify +/-12 dB encoding in 0.5 dB steps to 0x00..0x30."""
        assert TriadConnection._encode_db_offset(-12.0) == 0x00
        assert TriadConnection._encode_db_offset(0.0) == 0x18
        assert TriadConnection._encode_db_offset(12.0) == 0x30
        assert TriadConnection._encode_db_offset(2.5) == 0x1D
        assert TriadConnection._encode_db_offset(-99.0) == 0x00
        assert TriadConnection._encode_db_offset(99.0) == 0x30

    def test_parse_trailing_float(self) -> None:
        """Verify numeric parsing after ':' in Triad ASCII replies."""
        assert TriadConnection._parse_trailing_float("Get Out[1] Bass : -2.5") == -2.5
        assert TriadConnection._parse_trailing_float("Get Out[1] Gain : +5.0") == 5.0
        assert TriadConnection._parse_trailing_float("No number here") is None

    def test_parse_balance(self) -> None:
        """Verify Balance ASCII parsing for Center, Left, and Right offsets."""
        assert TriadConnection._parse_balance("Get Out[1] Balance : Bal Center") == 0.0
        assert TriadConnection._parse_balance("Get Out[1] Balance : Bal R 1.5") == 1.5
        assert TriadConnection._parse_balance("Get Out[1] Balance : Bal L 2") == -2.0

    @pytest.mark.asyncio
    async def test_eq_band_commands(self) -> None:
        """Verify 5-band EQ frequency and gain wire commands."""
        conn = TriadConnection("127.0.0.1", 52000)
        conn._send_command = create_async_mock_method(
            return_value="Get Out[4] Band 3 Freq : 800 Hz"
        )
        freq = await conn.get_output_band_freq(4, 3)
        assert freq == "800 Hz"
        assert conn._send_command.call_args[0][0] == bytearray.fromhex("FF55040322F503")

        conn._send_command = create_async_mock_method(
            return_value="Get Out[4] Band 3 Gain : -1.0"
        )
        gain = await conn.get_output_band_gain(4, 3)
        assert gain == -1.0
        assert conn._send_command.call_args[0][0] == bytearray.fromhex("FF55040327F503")

        conn._send_command = create_async_mock_method(return_value="Set Band 3 Gain")
        await conn.set_output_band_gain(4, 3, 2.5)
        assert conn._send_command.call_args[0][0] == bytearray.fromhex("FF55040327031D")

    @pytest.mark.asyncio
    async def test_tone_mode_loudness_max_vol_and_input_gain(self) -> None:
        """Verify bass, treble, balance, loudness, mode, max vol, and input gain."""
        conn = TriadConnection("127.0.0.1", 52000)

        conn._send_command = create_async_mock_method(
            return_value="Get Out[1] Bass : 3.0"
        )
        assert await conn.get_output_bass(1) == 3.0
        assert conn._send_command.call_args[0][0] == bytearray.fromhex("FF5504032FF500")

        conn._send_command = create_async_mock_method(return_value="Set Bass")
        await conn.set_output_bass(1, -2.0)
        assert conn._send_command.call_args[0][0] == bytearray.fromhex("FF5504032F0014")

        conn._send_command = create_async_mock_method(
            return_value="Get Out[1] Loudness : On"
        )
        assert await conn.get_output_loudness(1) is True
        conn._send_command = create_async_mock_method(return_value="Set Loudness")
        await conn.set_output_loudness(1, on=False)
        assert conn._send_command.call_args[0][0] == bytearray.fromhex("FF5503031B00")

        conn._send_command = create_async_mock_method(
            return_value="Get Out[1] Stereo Mono : Mono"
        )
        assert await conn.get_output_stereo_mode(1) == "Mono"
        conn._send_command = create_async_mock_method(return_value="Set Stereo")
        await conn.set_output_stereo_mode(1, "Stereo")
        assert conn._send_command.call_args[0][0] == bytearray.fromhex("FF5503031000")

        conn._send_command = create_async_mock_method(
            return_value="Get Out[1] Max Volume : 0.0 dB"
        )
        assert await conn.get_output_max_volume(1) == 100
        conn._send_command = create_async_mock_method(return_value="Set Max Volume")
        await conn.set_output_max_volume(1, 80)
        assert conn._send_command.call_args[0][0] == bytearray.fromhex("FF5504031F0050")

        conn._send_command = create_async_mock_method(
            return_value="Get In[2] input gain : -3.5"
        )
        assert await conn.get_input_gain(2) == -3.5
        assert conn._send_command.call_args[0][0] == bytearray.fromhex("FF55040204F501")

        conn._send_command = create_async_mock_method(return_value="Set input gain")
        await conn.set_input_gain(2, 1.5)
        assert conn._send_command.call_args[0][0] == bytearray.fromhex("FF55040204011B")


class TestTriadCoordinatorDsp:
    """Test TriadCoordinator DSP writes, reset, listeners, and background sync."""

    @pytest.mark.asyncio
    async def test_dsp_writes_update_cache_and_notify(self) -> None:
        """Verify coordinator DSP setters update cache and invoke listeners."""
        conn = MagicMock(spec=TriadConnection)
        conn.connect = create_async_mock_method()
        conn.disconnect = create_async_mock_method()
        conn.close_nowait = MagicMock()
        conn.set_output_band_gain = create_async_mock_method()
        conn.set_output_bass = create_async_mock_method()
        conn.set_output_treble = create_async_mock_method()
        conn.set_output_balance = create_async_mock_method()
        conn.set_output_loudness = create_async_mock_method()
        conn.set_output_stereo_mode = create_async_mock_method()
        conn.set_output_max_volume = create_async_mock_method()
        conn.set_input_gain = create_async_mock_method()

        coord = TriadCoordinator(
            TriadCoordinatorConfig(
                host="127.0.0.1",
                port=52000,
                input_count=8,
                min_send_interval=0.0,
                poll_interval=60.0,
            ),
            connection=conn,
        )
        await coord.start()
        try:
            notified = 0

            def _on_dsp() -> None:
                nonlocal notified
                notified += 1

            unsub = coord.add_dsp_listener(_on_dsp)
            await coord.set_output_band_gain(4, 1, 5.0)
            await coord.set_output_bass(4, 1.5)
            await coord.set_output_treble(4, -1.0)
            await coord.set_output_balance(4, 0.5)
            await coord.set_output_loudness(4, on=True)
            await coord.set_output_stereo_mode(4, "Mono")
            await coord.set_output_max_volume(4, 85)
            await coord.set_input_gain(1, -2.0)

            assert coord.get_dsp_value(("out", 4, "band_1_gain")) == 5.0
            assert coord.get_dsp_value(("out", 4, "bass")) == 1.5
            assert coord.get_dsp_value(("out", 4, "treble")) == -1.0
            assert coord.get_dsp_value(("out", 4, "balance")) == 0.5
            assert coord.get_dsp_value(("out", 4, "loudness")) is True
            assert coord.get_dsp_value(("out", 4, "mode")) == "Mono"
            assert coord.get_dsp_value(("out", 4, "max_volume")) == 85
            assert coord.get_dsp_value(("in", 1, "gain")) == -2.0
            assert notified == 8

            await coord.reset_output_eq(4)
            for band in range(1, 6):
                assert coord.get_dsp_value(("out", 4, f"band_{band}_gain")) == 0.0
            assert coord.get_dsp_value(("out", 4, "bass")) == 0.0
            assert coord.get_dsp_value(("out", 4, "treble")) == 0.0
            assert coord.get_dsp_value(("out", 4, "balance")) == 0.0
            unsub()
        finally:
            await coord.stop()

    @pytest.mark.asyncio
    async def test_schedule_dsp_sync_stops_cleanly(self) -> None:
        """Verify stop() cancels and awaits any pending background DSP sync task."""
        conn = MagicMock(spec=TriadConnection)
        conn.connect = create_async_mock_method()
        conn.close_nowait = MagicMock()
        coord = TriadCoordinator(
            TriadCoordinatorConfig(
                host="127.0.0.1",
                port=52000,
                input_count=8,
                min_send_interval=0.0,
                poll_interval=60.0,
            ),
            connection=conn,
        )
        await coord.start()
        coord.schedule_dsp_sync([1], [1])
        assert coord._dsp_sync_task is not None
        await asyncio.sleep(0)
        await coord.stop()
        assert coord._dsp_sync_task is None


class TestTriadDspPlatforms:
    """Test number, select, switch, and button DSP entity platforms."""

    @pytest.mark.asyncio
    async def test_platform_setup_and_attributes(self) -> None:
        """Verify all four DSP platforms create entities with channel attributes."""
        entry = _make_entry()
        coord = MagicMock(spec=TriadCoordinator)
        coord.is_available = True
        coord.get_dsp_value = MagicMock(
            side_effect=lambda key: (
                "63 Hz" if key == ("out", 1, "band_1_freq") else None
            )
        )
        coord.set_output_band_gain = create_async_mock_method()
        coord.set_output_stereo_mode = create_async_mock_method()
        coord.set_output_loudness = create_async_mock_method()
        coord.reset_output_eq = create_async_mock_method()
        entry.runtime_data = coord

        hass, registry = _make_hass_with_registry()

        with patch(
            "custom_components.triad_ams.dsp_common.er.async_get",
            return_value=registry,
        ):
            added_numbers: list[object] = []
            await number.async_setup_entry(
                hass, entry, lambda ents, **_kw: added_numbers.extend(ents)
            )
            # 2 active outputs * (5 bands + 3 tone + 1 max_vol) + 2 inputs = 20
            assert len(added_numbers) == 20
            band1 = added_numbers[0]
            assert isinstance(band1, number.TriadEqBandNumber)
            assert band1.extra_state_attributes == {"output_channel": 1}
            assert band1.name == "Output 1 EQ 1 \u00b7 63 Hz"
            band1.async_write_ha_state = MagicMock()
            await band1.async_set_native_value(3.5)
            coord.set_output_band_gain.assert_called_once_with(1, 1, 3.5)

            input_gain = added_numbers[-1]
            assert isinstance(input_gain, number.TriadInputGainNumber)
            assert input_gain.extra_state_attributes == {"input_channel": 2}

            added_selects: list[select.TriadOutputModeSelect] = []
            await select.async_setup_entry(
                hass, entry, lambda ents, **_kw: added_selects.extend(ents)
            )
            assert len(added_selects) == 2
            assert added_selects[0].extra_state_attributes == {"output_channel": 1}
            added_selects[0].async_write_ha_state = MagicMock()
            await added_selects[0].async_select_option("Mono")
            coord.set_output_stereo_mode.assert_called_once_with(1, "Mono")

            added_switches: list[switch.TriadLoudnessSwitch] = []
            await switch.async_setup_entry(
                hass, entry, lambda ents, **_kw: added_switches.extend(ents)
            )
            assert len(added_switches) == 2
            assert added_switches[0].extra_state_attributes == {"output_channel": 1}
            added_switches[0].async_write_ha_state = MagicMock()
            await added_switches[0].async_turn_on()
            coord.set_output_loudness.assert_called_once_with(1, on=True)

            added_buttons: list[button.TriadResetEqButton] = []
            await button.async_setup_entry(
                hass, entry, lambda ents, **_kw: added_buttons.extend(ents)
            )
            assert len(added_buttons) == 2
            assert added_buttons[0].extra_state_attributes == {"output_channel": 1}
            await added_buttons[0].async_press()
            coord.reset_output_eq.assert_called_once_with(1)

    def test_cleanup_platform_entities_removes_only_stale(self) -> None:
        """Verify stale DSP entities are removed while active ones remain."""
        entry = _make_entry()
        hass, registry = _make_hass_with_registry()

        keep = MagicMock(
            platform="triad_ams",
            domain="switch",
            config_entry_id=entry.entry_id,
            unique_id=f"{entry.entry_id}_output_1_loudness",
            entity_id="switch.output_1_loudness",
        )
        stale = MagicMock(
            platform="triad_ams",
            domain="switch",
            config_entry_id=entry.entry_id,
            unique_id=f"{entry.entry_id}_output_8_loudness",
            entity_id="switch.output_8_loudness",
        )
        other_domain = MagicMock(
            platform="triad_ams",
            domain="number",
            config_entry_id=entry.entry_id,
            unique_id=f"{entry.entry_id}_output_8_bass",
            entity_id="number.output_8_bass",
        )
        registry.entities = {
            keep.entity_id: keep,
            stale.entity_id: stale,
            other_domain.entity_id: other_domain,
        }

        with patch(
            "custom_components.triad_ams.dsp_common.er.async_get",
            return_value=registry,
        ):
            cleanup_platform_entities(hass, entry, "switch", {keep.unique_id})

        registry.async_remove.assert_called_once_with("switch.output_8_loudness")
