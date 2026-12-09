function calib = ler_calibracao_kitti(caminhoArquivo)
% LER_CALIBRACAO_KITTI Lê os parâmetros de calibração do arquivo calib_cam_to_cam.txt do KITTI.
%
% Entrada:
%   caminhoArquivo - Caminho completo para data/calib_cam_to_cam.txt
%
% Saída:
%   calib - Struct contendo matrizes intrínsecas, extrínsecas, projeção retificada
%           e parâmetros derivados para o par estéreo colorido (image_02 e image_03).

    if ~isfile(caminhoArquivo)
        error('Arquivo de calibração não encontrado: %s', caminhoArquivo);
    end

    fid = fopen(caminhoArquivo, 'r');
    if fid == -1
        error('Não foi possível abrir o arquivo: %s', caminhoArquivo);
    end
    cleanupObj = onCleanup(@() fclose(fid));

    raw = struct();
    while ~feof(fid)
        linha = strtrim(fgetl(fid));
        if isempty(linha) || ~contains(linha, ':')
            continue;
        end
        idx = strfind(linha, ':');
        chave = strtrim(linha(1:idx(1)-1));
        valorStr = strtrim(linha(idx(1)+1:end));
        vals = str2num(valorStr); %#ok<ST2NM>
        if ~isempty(vals)
            raw.(chave) = vals;
        end
    end

    % Matrizes da câmera 02 (esquerda colorida) e 03 (direita colorida)
    calib.S_02      = raw.S_02;
    calib.K_02      = reshape(raw.K_02, [3, 3])';
    calib.D_02      = raw.D_02;
    calib.R_02      = reshape(raw.R_02, [3, 3])';
    calib.T_02      = raw.T_02(:);
    calib.S_rect_02 = raw.S_rect_02;
    calib.R_rect_02 = reshape(raw.R_rect_02, [3, 3])';
    calib.P_rect_02 = reshape(raw.P_rect_02, [4, 3])';

    calib.S_03      = raw.S_03;
    calib.K_03      = reshape(raw.K_03, [3, 3])';
    calib.D_03      = raw.D_03;
    calib.R_03      = reshape(raw.R_03, [3, 3])';
    calib.T_03      = raw.T_03(:);
    calib.S_rect_03 = raw.S_rect_03;
    calib.R_rect_03 = reshape(raw.R_rect_03, [3, 3])';
    calib.P_rect_03 = reshape(raw.P_rect_03, [4, 3])';

    % Parâmetros intrínsecos retificados (iguais para 02 e 03)
    calib.fx = calib.P_rect_02(1, 1);
    calib.fy = calib.P_rect_02(2, 2);
    calib.cx = calib.P_rect_02(1, 3);
    calib.cy = calib.P_rect_02(2, 3);

    % Baseline em metros entre a câmera 02 (esquerda) e a câmera 03 (direita)
    % Em P_rect, o elemento (1,4) é -fx * tx (ou +fx * tx conforme convenção do KITTI)
    tx_02 = calib.P_rect_02(1, 4) / calib.fx;
    tx_03 = calib.P_rect_03(1, 4) / calib.fx;
    calib.baseline = abs(tx_02 - tx_03);
end
