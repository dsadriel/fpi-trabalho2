function verificar_retificacao(imgEsq, imgDir, calib, caminhoSaida)
% VERIFICAR_RETIFICACAO Verifica o alinhamento epipolar horizontal do par estéreo retificado.
%
% Como as imagens do dataset KITTI (1242x375) já correspondem a S_rect_02/S_rect_03,
% esta função confirma as dimensões retificadas e gera uma figura com linhas epipolares
% horizontais sobrepostas ao par estéreo para documentação no relatório.

    [hE, wE, ~] = size(imgEsq);
    [hD, wD, ~] = size(imgDir);

    fprintf('=== Verificação de Calibração e Retificação ===\n');
    fprintf('Dimensão imagem esquerda (image_02): %d x %d\n', wE, hE);
    fprintf('Dimensão imagem direita  (image_03): %d x %d\n', wD, hD);
    fprintf('Dimensão retificada em calib_cam_to_cam.txt (S_rect_02): %d x %d\n', ...
        round(calib.S_rect_02(1)), round(calib.S_rect_02(2)));
    fprintf('Distância focal retificada (fx = fy): %.4f px\n', calib.fx);
    fprintf('Ponto principal retificado (cx, cy): (%.2f, %.2f) px\n', calib.cx, calib.cy);
    fprintf('Baseline entre image_02 e image_03: %.4f m (%.2f cm)\n', ...
        calib.baseline, calib.baseline * 100);

    if wE == round(calib.S_rect_02(1)) && hE == round(calib.S_rect_02(2))
        fprintf('Status: Par estéreo JÁ RETIFICADO (câmeras paralelas, linhas epipolares horizontais).\n\n');
    else
        warning('As dimensões da imagem diferem de S_rect_02. Verifique se a retificação adicional é necessária.');
    end

    % Monta visualização lado a lado com linhas epipolares horizontais
    parLadoALado = [imgEsq, imgDir];
    fig = figure('Name', 'Verificação da Retificação (Linhas Epipolares)', ...
                 'Color', 'w', 'Position', [100, 100, 1200, 380]);
    imshow(parLadoALado);
    hold on;

    % Linha divisória vertical entre esquerda e direita
    xline(wE + 0.5, 'y-', 'LineWidth', 1.5);

    % Linhas epipolares horizontais a cada 40 pixels
    linhasY = 40:40:(hE - 20);
    for y = linhasY
        plot([1, wE + wD], [y, y], 'c--', 'LineWidth', 0.9);
    end

    title(sprintf('Par Estéreo Retificado (image\\_02 | image\\_03) — f = %.1f px, B = %.3f m', ...
        calib.fx, calib.baseline), 'FontSize', 11);
    hold off;

    if nargin >= 4 && ~isempty(caminhoSaida)
        exportgraphics(fig, caminhoSaida, 'Resolution', 150);
    end
end
